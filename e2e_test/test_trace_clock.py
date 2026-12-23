import json
import sys
import time
from datetime import datetime, timezone
from functools import partial
from unittest.mock import Mock

from appworld.apps.api_lib import set_local_date_and_time, unset_local_date_and_time
from freezegun.config import settings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer

from e2e_test import runner


def test_nested_run_keeps_wall_time_while_task_clock_is_frozen(monkeypatch, tmp_path):
    simulated = datetime(2023, 5, 18, 12)
    client = Mock()
    client.tracing_queue = None

    def finish_turn(state):
        time.sleep(0.02)
        return {"messages": [AIMessage(content="done", additional_kwargs={"task_complete": True})]}

    def run_task(task_id, *, recorder, feature_flags):
        freezer = set_local_date_and_time(simulated)
        try:
            assert datetime.now() == simulated
            RunnableLambda(finish_turn).invoke(
                {"instruction": task_id, "messages": []},
                config={"run_name": "assessment", "metadata": {"langgraph_node": "assessment"}},
            )
        finally:
            unset_local_date_and_time(freezer)
        return {"answer": "done", "evaluation": {"success": True}}

    monkeypatch.setattr(settings, "default_ignore_list", list(settings.default_ignore_list))
    monkeypatch.setattr(runner, "run_task", run_task)
    monkeypatch.setattr(runner, "RECORDS_ROOT", tmp_path)
    monkeypatch.setattr(runner, "LangChainTracer", partial(LangChainTracer, client=client))
    monkeypatch.setattr(sys, "argv", ["runner", "test-task"])
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")

    before = datetime.now(timezone.utc)
    assert runner.main() == 0
    after = datetime.now(timezone.utc)

    children = [call.kwargs for call in client.create_run.call_args_list if call.kwargs["parent_run_id"]]
    child, = children
    updates = {call.args[0]: call.kwargs for call in client.update_run.call_args_list}
    assert before <= child["start_time"] <= updates[child["id"]]["end_time"] <= after

    run_path, = tmp_path.glob("batch*/test-task/*/run.json")
    run = json.loads(run_path.read_text())
    turn = json.loads((run_path.parent / "turns" / "0001.json").read_text())
    assert run["trace_id"] == str(child["parent_run_id"])
    assert run["status"] == "passed"
    assert before <= datetime.fromisoformat(turn["started_at"]) <= datetime.fromisoformat(turn["ended_at"]) <= after
    assert 10 <= turn["duration_ms"] <= run["duration_ms"] + 1
