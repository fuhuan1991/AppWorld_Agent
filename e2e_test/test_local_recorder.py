import json
from unittest.mock import Mock, create_autospec
from uuid import uuid4

import pytest
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

from appworld_agent.agent.agent import build_graph
from appworld_agent.agent.assessmentNode import AssessmentError
from appworld_agent.toolBox.toolbox import Toolbox
from e2e_test.local_recorder import LocalRecorder


INSTRUCTION = "Report that the playlist is ready."
PLAN = [{"goal": INSTRUCTION, "status": "in_progress"}]
REPORT = {
    "type": "call_tool",
    "tool_name": "supervisor.complete_task",
    "arguments": {"status": "success", "answer": "Ready."},
}
FINISH = {"type": "finish", "answer": "Ready."}


def response(arguments):
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "type": "function",
            "id": "provider-call",
            "function": {"name": "AssessmentOutput", "arguments": arguments},
        }],
    }
    return {
        "choices": [{"message": message}],
        "usage": {"prompt_tokens": 17, "completion_tokens": 3, "total_tokens": 20},
    }


def invoke(recorder, toolbox, model_side_effect):
    client = Mock()
    client.create.side_effect = model_side_effect
    model = ChatOpenAI(api_key="test-key", client=client, async_client=Mock())
    with tracing_context(enabled=False):
        graph = build_graph(model, toolbox=toolbox)
        return graph.invoke({"instruction": INSTRUCTION}, config={"callbacks": [recorder]})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def recorder(tmp_path):
    return LocalRecorder(tmp_path, "local-task", uuid4(), "test-batch", "local-e2e")


def test_recovered_tool_error_and_finish_form_three_turns(recorder):
    toolbox = create_autospec(Toolbox, instance=True)
    toolbox.call_tool.side_effect = [ValueError("Try again"), "Report accepted."]
    arguments = [
        json.dumps({"decision": REPORT, "plan_update": PLAN}),
        json.dumps({"decision": REPORT}),
        json.dumps({"decision": FINISH}),
    ]
    result = invoke(recorder, toolbox, [response(args) for args in arguments])
    evaluation = {"success": True, "passes": ["answer", "state"]}
    recorder.finish({"answer": result["messages"][-1].content, "evaluation": evaluation})

    run = read(recorder.directory / "run.json")
    assert run["status"] == "passed"
    assert run["answer"] == "Ready."
    assert run["evaluation"] == evaluation
    assert run["turn_count"] == 3
    assert run["metrics"]["total_tokens"] == 60

    files = sorted((recorder.directory / "turns").glob("*.json"))
    assert [file.name for file in files] == ["0001.json", "0002.json", "0003.json"]
    first, second, third = map(read, files)
    assert first["initial_state"]["instruction"] == INSTRUCTION
    assert first["initial_state"]["messages"] == []
    assert "initial_state" not in second
    assert first["decision"] == {"plan_update": PLAN, "decision": REPORT}
    assert [change["node"] for change in first["state_changes"]] == ["assessment", "effect"]
    assert first["state_changes"][0]["update"]["plan"] == PLAN

    first_call, = first["llm_calls"]
    assert first_call["metrics"]["input_tokens"] == 17
    assert first["metrics"]["total_tokens"] == 20
    tool, = first_call["input"]["tools"]
    assert tool["function"]["name"] == "AssessmentOutput"
    assert first_call["input"]["tool_choice"]["function"]["name"] == "AssessmentOutput"
    raw_call, = first_call["output"]["additional_kwargs"]["tool_calls"]
    assert raw_call["function"]["arguments"] == arguments[0]
    execution = first["tool_execution"]
    assert execution["id"] == execution["response"]["tool_call_id"]
    assert execution["args"]["tool_name"] == "supervisor.complete_task"
    assert execution["status"] == "error"
    assert execution["response"]["content"] == "ValueError: Try again"
    second_input = second["llm_calls"][0]["input"]["messages"]
    second_context = json.loads(second_input[-1]["content"])
    assert second_context["messages"][-1]["content"] == execution["response"]["content"]
    assert second["tool_execution"]["status"] == "success"
    assert third["decision"]["decision"] == FINISH
    assert third["tool_execution"] is None
    assert [change["node"] for change in third["state_changes"]] == ["assessment"]


def test_malformed_function_arguments_survive_parser_error(recorder):
    toolbox = create_autospec(Toolbox, instance=True)
    malformed = '{"decision": NOT_JSON}'
    with pytest.raises(AssessmentError) as error:
        invoke(recorder, toolbox, [response(malformed)])
    recorder.fail(error.value, "graph")

    turn = read(recorder.directory / "turns" / "0001.json")
    raw_call, = turn["llm_calls"][0]["output"]["additional_kwargs"]["tool_calls"]
    assert raw_call["function"]["arguments"] == malformed
    assert turn["decision"] is None
    assert turn["error"]
    assert read(recorder.directory / "run.json")["status"] == "error"
    assert toolbox.method_calls == []


def test_input_is_durable_before_model_timeout(recorder):
    def timeout(**kwargs):
        pending = read(recorder.directory / "turns" / "0001.json")
        call, = pending["llm_calls"]
        assert call["output"] is None
        assert call["input"]["messages"][-1]["content"] == kwargs["messages"][-1]["content"]
        raise TimeoutError("Model deadline exceeded")

    toolbox = create_autospec(Toolbox, instance=True)
    with pytest.raises(AssessmentError, match="TimeoutError") as error:
        invoke(recorder, toolbox, timeout)
    recorder.fail(error.value, "graph")

    turn = read(recorder.directory / "turns" / "0001.json")
    call, = turn["llm_calls"]
    assert call["output"] is None
    assert call["error"]["type"] == "TimeoutError"
    assert call["error"]["message"] == "Model deadline exceeded"
    assert call["metrics"]["estimated_cost_usd"] is None
    assert read(recorder.directory / "run.json")["metrics"]["total_tokens"] is None


def test_repeated_task_creates_isolated_records(tmp_path):
    traces = [uuid4(), uuid4()]
    runs = [LocalRecorder(tmp_path, "same-task", trace, "one-batch", "project") for trace in traces]
    for index, run in enumerate(runs):
        run.finish({"evaluation": {"success": index == 0}, "answer": str(index)})
        assert run.directory == tmp_path / "same-task" / str(traces[index])
    first, second = [read(run.directory / "run.json") for run in runs]
    assert (first["status"], second["status"]) == ("passed", "failed")
    assert (first["trace_id"], second["trace_id"]) == tuple(map(str, traces))
