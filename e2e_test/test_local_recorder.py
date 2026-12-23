import json
import sys
from functools import partial
from unittest.mock import Mock, create_autospec
from uuid import uuid4

import pytest
from freezegun.config import settings
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

from appworld_agent import feature_flags
from appworld_agent.agent.agent import build_graph
from appworld_agent.agent.assessmentNode import AssessmentError
from appworld_agent.toolBox.toolbox import Toolbox
from e2e_test import runner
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


def fake_model(model_side_effect):
    client = Mock()
    client.create.side_effect = model_side_effect
    return ChatOpenAI(api_key="test-key", client=client, async_client=Mock())


def invoke(recorder, toolbox, model_side_effect):
    model = fake_model(model_side_effect)
    with tracing_context(enabled=False):
        graph = build_graph(model, toolbox=toolbox)
        return graph.invoke({"instruction": INSTRUCTION}, config={"callbacks": [recorder]})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def recorder(tmp_path):
    return LocalRecorder(
        tmp_path, "local-task", uuid4(), "test-batch", "local-e2e",
        feature_flags=feature_flags.FeatureFlags(KEY_WORD_TOOL_SERCH=False),
    )


@pytest.fixture
def toolbox():
    mock = create_autospec(Toolbox, instance=True)
    mock.feature_flags = feature_flags.FeatureFlags(KEY_WORD_TOOL_SERCH=False)
    return mock


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_records_toolbox_mode_and_discovery_turn(tmp_path, monkeypatch, enabled):
    path = tmp_path / "feature_flags.toml"
    path.write_text(f"KEY_WORD_TOOL_SERCH = {str(enabled).lower()}\n")
    monkeypatch.setattr(feature_flags, "FEATURE_FLAGS_PATH", path)
    monkeypatch.setenv("KEY_WORD_TOOL_SERCH", "0" if enabled else "1")
    flags = feature_flags.load_feature_flags()
    trace_id = uuid4()
    recorder = LocalRecorder(tmp_path, "local-task", trace_id, "test-batch", "local-e2e", feature_flags=flags)
    batch = "batch1" if enabled else "batch0"
    assert recorder.directory == tmp_path / batch / "local-task" / str(trace_id)
    # A config edit during this task must not change its tool availability.
    path.write_text(f"KEY_WORD_TOOL_SERCH = {str(not enabled).lower()}\n")

    env = Mock()
    env.world.output_directory = recorder.directory
    env.world.task.app_descriptions = {"supervisor": "Manage tasks."}
    env.world.task.api_docs = {"supervisor": {"complete_task": {"description": "Report completion."}}}
    env.world.apis = {"supervisor": {"complete_task": Mock(return_value="Report accepted.")}}
    env.get_instruction.return_value = INSTRUCTION
    env.evaluate.return_value.to_dict.return_value = {"success": True}
    monkeypatch.setattr(runner, "Environment", Mock(return_value=env))

    if enabled:
        discovery = {"type": "tool_search", "queries": [
            {"app_name": "spotify", "keywords": ["playlist"]},
            {"app_name": "supervisor", "keywords": ["complete", "task"]},
        ]}
        expected = {
            "tools": [{
                "name": "supervisor.complete_task", "description": "Report completion.",
                "required": {}, "optional": {},
            }],
            "misses": [{"query_index": 0, "reason": "unknown_app"}],
        }
    else:
        discovery = {"type": "list_apps"}
        expected = {"supervisor": "Manage tasks."}
    model = fake_model([
        response(json.dumps({"plan_update": PLAN, "decision": discovery})),
        response(json.dumps({"decision": REPORT})),
        response(json.dumps({"decision": FINISH})),
    ])
    monkeypatch.setattr(runner, "build_graph", partial(build_graph, model))
    task = RunnableLambda(partial(runner.run_task, recorder=recorder, feature_flags=flags))
    with tracing_context(enabled=False):
        result = task.invoke("local-task", config={"callbacks": [recorder]})
    recorder.finish(result)

    run = read(recorder.directory / "run.json")
    assert run["feature_flags"] == {"KEY_WORD_TOOL_SERCH": enabled}
    assert run["turn_count"] == 3
    assert run["metrics"]["input_tokens"] == 51
    first = read(recorder.directory / "turns" / "0001.json")
    assert first["decision"]["decision"] == discovery
    first_call, = first["llm_calls"]
    assert first_call["input"]["tool_choice"]["function"]["name"] == "AssessmentOutput"
    execution = first["tool_execution"]
    assert execution["name"] == discovery["type"]
    assert execution["id"] == execution["response"]["tool_call_id"]
    assert execution["status"] == "success"
    assert json.loads(execution["response"]["content"]) == expected


def test_recovered_tool_error_and_finish_form_three_turns(recorder, toolbox):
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


def test_malformed_function_arguments_survive_parser_error(recorder, toolbox):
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


def test_input_is_durable_before_model_timeout(recorder, toolbox):
    def timeout(**kwargs):
        pending = read(recorder.directory / "turns" / "0001.json")
        call, = pending["llm_calls"]
        assert call["output"] is None
        assert call["input"]["messages"][-1]["content"] == kwargs["messages"][-1]["content"]
        raise TimeoutError("Model deadline exceeded")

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


def test_runner_reloads_flags_between_tasks_even_on_environment_error(tmp_path, monkeypatch):
    path = tmp_path / "feature_flags.toml"
    path.write_text("KEY_WORD_TOOL_SERCH = false\n")
    monkeypatch.setattr(feature_flags, "FEATURE_FLAGS_PATH", path)
    monkeypatch.setattr(runner, "RECORDS_ROOT", tmp_path)
    monkeypatch.setattr(settings, "default_ignore_list", list(settings.default_ignore_list))
    client = Mock()
    client.tracing_queue = None
    monkeypatch.setattr(runner, "LangChainTracer", partial(LangChainTracer, client=client))
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(sys, "argv", ["runner", "same-task", "same-task"])

    def fail_environment(task_id, api_url):
        path.write_text("KEY_WORD_TOOL_SERCH = true\n")
        raise RuntimeError("Environment unavailable")

    monkeypatch.setattr(runner, "Environment", fail_environment)
    assert runner.main() == 1
    runs = []
    for batch, enabled in [("batch0", False), ("batch1", True)]:
        file, = (tmp_path / batch / "same-task").glob("*/run.json")
        run = read(file)
        assert run["status"] == "error"
        assert run["stage"] == "environment"
        assert run["feature_flags"] == {"KEY_WORD_TOOL_SERCH": enabled}
        runs.append(run)
    assert runs[0]["batch_id"] == runs[1]["batch_id"]
    assert runs[0]["trace_id"] != runs[1]["trace_id"]


def test_repeated_task_creates_isolated_records(tmp_path):
    traces = [uuid4(), uuid4()]
    flags = feature_flags.FeatureFlags(KEY_WORD_TOOL_SERCH=False)
    runs = [
        LocalRecorder(tmp_path, "same-task", trace, "one-batch", "project", feature_flags=flags)
        for trace in traces
    ]
    for index, run in enumerate(runs):
        run.finish({"evaluation": {"success": index == 0}, "answer": str(index)})
        assert run.directory == tmp_path / "batch0" / "same-task" / str(traces[index])
    first, second = [read(run.directory / "run.json") for run in runs]
    assert (first["status"], second["status"]) == ("passed", "failed")
    assert (first["trace_id"], second["trace_id"]) == tuple(map(str, traces))
