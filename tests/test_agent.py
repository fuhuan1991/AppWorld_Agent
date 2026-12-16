import json
from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from appworld_agent.agent import agent
from appworld_agent.agent.assessmentNode import AssessmentError, AssessmentOutput, assessment
from appworld_agent.agent.model import ModelConfigurationError, load_model
from appworld_agent.toolBox.toolbox import Toolbox


GOAL = {"goal": "Find Alice's number", "status": "in_progress"}
INSTRUCTION = "Find Alice's phone number."
INITIAL = {"instruction": INSTRUCTION, "messages": []}
DISCOVER = {"type": "list_apps"}
REPORT = {
    "type": "call_tool",
    "tool_name": "supervisor.complete_task",
    "arguments": {"status": "success", "answer": "123"},
}
FINISH = {"type": "finish", "answer": "Alice's number is 123."}


def completion(message):
    return {"choices": [{"message": {"role": "assistant", **message}}]}


def reply(decision, plan=None):
    output = {"decision": decision}
    if plan is not None:
        output["plan_update"] = plan
    return completion({"content": None, "tool_calls": [{
        "type": "function", "id": "assessment-call",
        "function": {"name": "AssessmentOutput", "arguments": json.dumps(output)},
    }]})


def fake_model(*responses):
    client = Mock()
    client.create.side_effect = responses
    return ChatOpenAI(api_key="test-key", client=client, async_client=Mock())


def assess(state, model):
    structured = model.with_structured_output(AssessmentOutput, method="function_calling")
    return assessment(state, model=structured)


@pytest.fixture
def toolbox():
    return create_autospec(Toolbox, instance=True)


def test_graph_updates_plan_then_reports_and_finishes(toolbox):
    lookup = {"type": "call_tool", "tool_name": "phone.search_contacts", "arguments": {"name": "Alice"}}
    active = [GOAL, {"goal": "Report the answer", "status": "pending"}]
    revised = [dict(GOAL, status="done"), {"goal": "Report the answer", "status": "in_progress"}]
    done = [dict(step, status="done") for step in revised]
    model = fake_model(reply(lookup, active), reply(REPORT, revised), reply(FINISH, done))
    toolbox.call_tool.side_effect = ["Alice: 123", "Task marked complete."]
    result = agent.build_graph(model, toolbox=toolbox).invoke({"instruction": INSTRUCTION})

    assert toolbox.method_calls == [
        call.call_tool(tool_name=lookup["tool_name"], arguments=lookup["arguments"]),
        call.call_tool(tool_name=REPORT["tool_name"], arguments=REPORT["arguments"]),
    ]

    assert model.client.create.call_count == 3
    history = result["messages"]
    assert len(history) == 5
    assert history[0].tool_calls[0]["args"] == {"tool_name": lookup["tool_name"], "arguments": lookup["arguments"]}
    assert history[2].tool_calls[0]["args"] == {"tool_name": REPORT["tool_name"], "arguments": REPORT["arguments"]}
    assert history[1].tool_call_id != history[3].tool_call_id
    assert history[-1].content == FINISH["answer"]
    assert history[-1].additional_kwargs["task_complete"] is True
    assert result["plan"] == done
    context = json.loads(model.client.create.call_args_list[1].kwargs["messages"][1]["content"])
    assert context["instruction"] == INSTRUCTION
    assert context["plan"] == active
    assert context["messages"][0]["tool_calls"][0]["id"] == context["messages"][1]["tool_call_id"]
    assert context["messages"][1]["content"] == "Alice: 123"


def test_graph_sends_native_tool_schema(toolbox):
    model = fake_model(reply(DISCOVER, [GOAL]))
    updates = agent.build_graph(model, toolbox=toolbox).stream({"instruction": INSTRUCTION})
    try:
        assert next(updates)["assessment"]["messages"][0].tool_calls[0]["name"] == "list_apps"
    finally:
        updates.close()

    payload = model.client.create.call_args.kwargs
    assert "response_format" not in payload
    assert payload["parallel_tool_calls"] is False
    assert payload["tool_choice"]["function"]["name"] == "AssessmentOutput"
    tool, = payload["tools"]
    schema = tool["function"]["parameters"]
    alternatives = schema["properties"]["decision"]["anyOf"]
    assert {
        variant["properties"]["type"]["enum"][0]: set(variant["required"])
        for variant in alternatives
    } == {
        "list_apps": {"type"},
        "list_tools": {"type", "app_name"},
        "get_tool_description": {"type", "tool_name"},
        "call_tool": {"type", "tool_name", "arguments"},
        "finish": {"type", "answer"},
    }


@pytest.mark.parametrize("decision, arguments", [
    (DISCOVER, {}),
    ({"type": "list_tools", "app_name": "phone"}, {"app_name": "phone"}),
    ({"type": "get_tool_description", "tool_name": "phone.search_contacts"},
     {"tool_name": "phone.search_contacts"}),
    (REPORT, {"tool_name": REPORT["tool_name"], "arguments": REPORT["arguments"]}),
])
def test_effect_dispatches_native_decision(decision, arguments, toolbox):
    update = assess(INITIAL, fake_model(reply(decision, [GOAL])))
    call, = update["messages"][0].tool_calls
    method = getattr(toolbox, decision["type"])
    method.return_value = [{"name": "Alice"}]
    response, = agent.effect(update, toolbox=toolbox)["messages"]

    method.assert_called_once_with(**arguments)
    assert len(toolbox.method_calls) == 1
    assert response.tool_call_id == call["id"]
    assert response.status == "success"
    assert json.loads(response.content) == method.return_value


def report_state(*, status="success", call_id="report", report_status="success"):
    request = AIMessage(content="", tool_calls=[{
        "name": "call_tool", "id": "report", "args": {
            "tool_name": "supervisor.complete_task", "arguments": {"status": report_status},
        },
    }])
    response = ToolMessage(content="Report response", tool_call_id=call_id, status=status)
    return {"instruction": INSTRUCTION, "plan": [GOAL], "messages": [request, response]}


@pytest.mark.parametrize("state", [
    dict(INITIAL, plan=[GOAL]), report_state(status="error"), report_state(report_status="fail"),
])
def test_finish_requires_acknowledged_success_report(state):
    with pytest.raises(AssessmentError, match="successful completion report"):
        assess(state, model=fake_model(reply(FINISH)))


def test_failed_report_can_recover_and_preserve_plan():
    model = fake_model(reply(REPORT))
    update = assess(report_state(status="error"), model=model)
    assert "plan" not in update
    assert update["messages"][0].tool_calls[0]["args"] == {"tool_name": REPORT["tool_name"], "arguments": REPORT["arguments"]}
    context = json.loads(model.client.create.call_args.kwargs["messages"][1]["content"])
    assert context["messages"][-1]["status"] == "error"


def test_mismatched_tool_response_stops_before_model_call():
    model = fake_model()
    with pytest.raises(AssessmentError, match="does not match"):
        assess(report_state(call_id="unrelated"), model=model)
    model.client.create.assert_not_called()


def test_failed_tool_report_reaches_assessment_and_blocks_finish(toolbox):
    toolbox.call_tool.side_effect = TimeoutError("Request timed out")
    model = fake_model(reply(REPORT, [GOAL]), reply(FINISH))
    graph = agent.build_graph(model, toolbox=toolbox)

    with pytest.raises(AssessmentError, match="successful completion report"):
        graph.invoke({"instruction": INSTRUCTION})

    toolbox.call_tool.assert_called_once_with(tool_name=REPORT["tool_name"], arguments=REPORT["arguments"])
    history = json.loads(model.client.create.call_args.kwargs["messages"][1]["content"])["messages"]
    assert history[-1]["tool_call_id"] == history[-2]["tool_calls"][0]["id"]
    assert history[-1]["status"] == "error"
    assert history[-1]["content"] == "TimeoutError: Request timed out"


def test_effect_rejects_unknown_action(toolbox):
    request = AIMessage(content="", tool_calls=[{"id": "1", "name": "_resolve_tool", "args": {}}])
    response, = agent.effect({"messages": [request]}, toolbox=toolbox)["messages"]
    assert response.status == "error"
    assert response.tool_call_id == "1"
    assert "Unknown toolbox action" in response.content
    assert toolbox.method_calls == []


def test_effect_requires_call_id_before_execution(toolbox):
    request = AIMessage(content="", tool_calls=[{"id": None, "name": "list_apps", "args": {}}])
    with pytest.raises(AssessmentError, match="call ID"):
        agent.effect({"messages": [request]}, toolbox=toolbox)
    assert toolbox.method_calls == []


def test_effect_explains_unserializable_result(toolbox):
    toolbox.call_tool.return_value = object()
    request = report_state()["messages"][0]
    response, = agent.effect({"messages": [request]}, toolbox=toolbox)["messages"]
    assert response.status == "error"
    assert response.tool_call_id == "report"
    assert "Tool ran, but its result could not be serialized" in response.content
    toolbox.call_tool.assert_called_once()


@pytest.mark.parametrize("response, error", [
    (completion({"content": "I will look for Alice."}), "Invalid assessment output"),
    (reply(DISCOVER), "must create a plan"),
    (reply(DISCOVER, []), "Invalid assessment output"),
    (reply(DISCOVER, [dict(GOAL, status="unknown")]), "Invalid assessment output"),
    (reply(dict(DISCOVER, type="unknown"), [GOAL]), "Invalid assessment output"),
    (reply(dict(DISCOVER, arguments={"extra": 123}), [GOAL]), "Invalid assessment output"),
    (reply(dict(DISCOVER, type="list_tools"), [GOAL]), "Invalid assessment output"),
    (reply([DISCOVER, FINISH], [GOAL]), "Invalid assessment output"),
])
def test_invalid_decision_does_not_modify_state(response, error):
    state = {"instruction": INSTRUCTION, "messages": []}
    model = fake_model(response)
    with pytest.raises(AssessmentError, match=error):
        assess(state, model=model)
    assert state == INITIAL
    model.client.create.assert_called_once()


def test_model_timeout_is_reported_once():
    model = fake_model(TimeoutError("Timed out"))
    with pytest.raises(AssessmentError, match="TimeoutError") as caught:
        assess(INITIAL, model=model)
    assert isinstance(caught.value.__cause__, TimeoutError)
    model.client.create.assert_called_once()


def test_configuration_selects_model_endpoint_key_and_timeout(tmp_path, monkeypatch):
    path = tmp_path / "custom.toml"
    path.write_text('[model]\nname="local-model"\nbase_url="http://localhost:8000/v1"\n'
                    'api_key_env="LOCAL_TEST_KEY"\ntimeout_seconds=9\n')
    monkeypatch.delenv("LOCAL_TEST_KEY", raising=False)
    with pytest.raises(ModelConfigurationError, match="LOCAL_TEST_KEY"):
        load_model(path)
    (tmp_path / "secrets.toml").write_text('LOCAL_TEST_KEY = "file-test-key"')
    assert load_model(path).openai_api_key.get_secret_value() == "file-test-key"
    monkeypatch.setenv("LOCAL_TEST_KEY", "test-key")
    model = load_model(path)
    assert model.openai_api_key.get_secret_value() == "test-key"
    assert model.model_name == "local-model"
    assert model.openai_api_base == "http://localhost:8000/v1"
    assert model.request_timeout == 9
    assert model.max_retries == 0


@pytest.mark.parametrize("model_name", ["gpt-6.2-sol", "local-model"])
def test_structured_request_uses_model_specific_defaults(tmp_path, monkeypatch, model_name):
    path = tmp_path / "model.toml"
    path.write_text(f'[model]\nname="{model_name}"\nbase_url="http://localhost/v1"\n'
                    'api_key_env="LOCAL_TEST_KEY"\ntimeout_seconds=9\n')
    monkeypatch.setenv("LOCAL_TEST_KEY", "test-key")
    model = load_model(path)
    if model_name == "gpt-6.2-sol":
        model.root_client = Mock()
        create = model.root_client.responses.create
        function = reply(DISCOVER, [GOAL])["choices"][0]["message"]["tool_calls"][0]["function"]
        item = SimpleNamespace(type="function_call", call_id="test-id", **function)
        create.return_value = SimpleNamespace(
            status="completed", id="test-response", model=model_name, output=[item],
            output_text="", usage=None,
        )
    else:
        model.client = Mock()
        create = model.client.create
        create.return_value = reply(DISCOVER, [GOAL])

    assert assess(INITIAL, model)["messages"][0].tool_calls[0]["name"] == "list_apps"
    payload = create.call_args.kwargs
    if model_name == "gpt-6.2-sol":
        assert "n" not in payload and "messages" not in payload
        assert [item["role"] for item in payload["input"]] == ["system", "user"]
        assert payload["tool_choice"]["name"] == "AssessmentOutput"
        assert payload["tools"][0]["strict"] is False
    else:
        assert payload["n"] == 1
        assert payload["tool_choice"]["function"]["name"] == "AssessmentOutput"


def test_invalid_model_config_reports_its_path(tmp_path):
    path = tmp_path / "broken.toml"
    path.write_text("[model")
    with pytest.raises(ModelConfigurationError, match="broken.toml"):
        load_model(path)
