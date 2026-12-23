"""Run AppWorld tasks and record each trace locally and in LangSmith."""

import argparse
import os
from functools import partial
from pathlib import Path
from uuid import uuid4

import freezegun
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import LangChainTracer
from pydantic import BaseModel, StrictStr, constr, parse_raw_as

from appworld_agent.agent.agent import build_graph
from appworld_agent.agent.model import DEFAULT_MODEL_CONFIG, read_file_secret
from appworld_agent.environment.environment import Environment
from appworld_agent.feature_flags import FeatureFlags, load_feature_flags
from appworld_agent.toolBox.toolbox import Toolbox
from e2e_test.local_recorder import LocalRecorder


TASK_LIST = Path(__file__).with_name("tasks.json")
RECORDS_ROOT = Path(__file__).resolve().parents[1] / "appworld_agent" / "records"


class TaskEntry(BaseModel):
    task_id: constr(strict=True, strip_whitespace=True, min_length=1)
    instruction: StrictStr | None = None


def load_task_ids(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".txt":
        return [line.strip() for line in content.splitlines() if line.strip()]
    entries = parse_raw_as(list[TaskEntry], content)
    return [entry.task_id for entry in entries]


def run_task(task_id: str, *, recorder: LocalRecorder, feature_flags: FeatureFlags) -> dict:
    recorder.set_stage("environment")
    env = Environment(task_id, os.environ.get("APPWORLD_API_URL", "http://127.0.0.1:9000"))
    try:
        recorder.set_environment(Path(env.world.output_directory).resolve())
        instruction = env.get_instruction()
        recorder.set_stage("model_setup")
        toolbox = Toolbox(env, feature_flags=feature_flags)
        graph = build_graph(toolbox=toolbox)

        recorder.set_stage("agent")
        result = graph.invoke({"instruction": instruction})

        recorder.set_stage("evaluation")
        outcome = {
            "answer": result["messages"][-1].content,
            "evaluation": env.evaluate().to_dict(),
        }
        recorder.set_stage("cleanup")
        return outcome
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_ids", nargs="*", help="Task IDs to run in order.")
    parser.add_argument("--tasks-file", type=Path, help="Read a JSON task list (or a legacy .txt list of IDs).")
    args = parser.parse_args()
    if args.task_ids and args.tasks_file:
        parser.error("Choose task IDs or --tasks-file.")
    task_ids = args.task_ids
    if not task_ids:
        path = args.tasks_file or TASK_LIST
        try:
            task_ids = load_task_ids(path)
        except (OSError, ValueError) as exc:
            parser.error(f"Cannot read task list {path}: {exc}")
    if not task_ids:
        parser.error("The task list is empty.")

    # The outer task trace starts before build_graph loads the model configuration.
    if not (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")):
        key = read_file_secret(DEFAULT_MODEL_CONFIG, "LANGSMITH_API_KEY")
        if not key:
            parser.error("Set LANGSMITH_API_KEY in secrets.toml or the environment.")
        os.environ["LANGSMITH_API_KEY"] = key

    project = os.environ.get("LANGSMITH_PROJECT", "appworld-agent-e2e")
    # Trace timestamps must use wall time while AppWorld freezes the task clock.
    freezegun.configure(extend_ignore_list=[
        "langchain_core", "langsmith", "langgraph", "e2e_test.local_recorder",
    ])
    tracer = LangChainTracer(project_name=project)
    batch_id = str(uuid4())
    print(f"LangSmith project: {project} | Batch: {batch_id}", flush=True)
    passed = 0
    try:
        for task_id in task_ids:
            trace_id = uuid4()
            recorder = None
            try:
                flags = load_feature_flags()
                recorder = LocalRecorder(
                    RECORDS_ROOT, task_id, trace_id, batch_id, project, feature_flags=flags,
                )
                print(f"Running {task_id} | Trace: {trace_id} | Local: {recorder.directory}", flush=True)
                task = RunnableLambda(partial(run_task, recorder=recorder, feature_flags=flags))
                result = task.invoke(task_id, config={
                    "run_name": f"appworld-{task_id}",
                    "run_id": trace_id,
                    "callbacks": [tracer, recorder],
                    "metadata": {"task_id": task_id, "batch_id": batch_id},
                    "recursion_limit": 100,
                })
                recorder.finish(result)
            except Exception as exc:
                if recorder is not None:
                    recorder.fail(exc, stage="task")
                print(f"ERROR {task_id}: {type(exc).__name__}: {exc}", flush=True)
                continue
            success = result["evaluation"]["success"]
            if success:
                passed += 1
            status = "PASS" if success else "FAIL"
            print(f"{status} {task_id}: {result['answer']}", flush=True)
    finally:
        tracer.wait_for_futures()
    print(f"Passed {passed}/{len(task_ids)} tasks.")
    return int(passed != len(task_ids))


if __name__ == "__main__":
    raise SystemExit(main())
