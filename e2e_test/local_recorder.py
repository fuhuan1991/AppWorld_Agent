"""Persist the E2E graph's model calls and state updates as readable task turns."""

import json
import os
import tempfile
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic_ns
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult
from langgraph.constants import TAG_HIDDEN

from appworld_agent.agent.model import DEFAULT_MODEL_CONFIG
from appworld_agent.feature_flags import FeatureFlags
from e2e_test.usage import call_metrics, sum_metrics


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _elapsed_ms(started: int) -> float:
    return round((monotonic_ns() - started) / 1_000_000, 3)


def _json_value(value):
    if isinstance(value, BaseMessage):
        return value.dict()
    if isinstance(value, (datetime, UUID)):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__} in a task trace.")


def _write_json(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", errors="backslashreplace", delete=False,
    ) as out:
        temporary = Path(out.name)
        try:
            json.dump(data, out, default=_json_value, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
            out.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _error(stage: str, exc: BaseException) -> dict:
    return {"stage": stage, "type": type(exc).__name__, "message": str(exc)}


def _model_config() -> dict:
    try:
        with DEFAULT_MODEL_CONFIG.open("rb") as config:
            settings = tomllib.load(config).get("model", {})
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    if not isinstance(settings, dict):
        return {}
    return {key: settings[key] for key in ("name", "timeout_seconds") if key in settings}


class LocalRecorder(BaseCallbackHandler):
    """Record one task. Graph executions visit assessment and effect sequentially."""

    raise_error = True
    run_inline = True

    def __init__(
        self, root: Path, task_id: str, trace_id: UUID, batch_id: str, project: str, *,
        feature_flags: FeatureFlags,
    ):
        if not task_id or task_id in {".", ".."} or Path(task_id).name != task_id:
            raise ValueError("A task ID must be one directory name.")
        batch_root = root / ("batch1" if feature_flags.keyword_tool_search else "batch0")
        task_root = batch_root / task_id
        if batch_root.is_symlink() or task_root.resolve().parent != batch_root.resolve():
            raise ValueError("The task directory must be inside the records directory.")
        self.directory = task_root / str(trace_id)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        (self.directory / "turns").mkdir(mode=0o700)
        self._started = monotonic_ns()
        self._turn: dict | None = None
        self._turn_start = 0
        self._nodes: dict[UUID, str] = {}
        self._descendants: set[UUID] = set()
        self._calls: dict[UUID, tuple[dict, int]] = {}
        self._metrics: dict[UUID, dict] = {}
        self._run = {
            "schema_version": 1, "task_id": task_id, "trace_id": str(trace_id),
            "batch_id": str(batch_id), "langsmith_project": project, "model_config": _model_config(),
            "feature_flags": feature_flags.dict(by_alias=True), "appworld_output_directory": None,
            "started_at": _now(), "ended_at": None,
            "duration_ms": None, "status": "started", "stage": "task", "turn_count": 0, "answer": None,
            "evaluation": None, "metrics": sum_metrics([]), "error": None,
        }
        self._save_run()

    def _save_run(self) -> None:
        self._run["metrics"] = sum_metrics(list(self._metrics.values()))
        _write_json(self.directory / "run.json", self._run)

    def _save_turn(self) -> None:
        turn = self._turn
        turn["metrics"] = sum_metrics([call["metrics"] for call in turn["llm_calls"]])
        _write_json(self.directory / "turns" / f"{turn['turn']:04d}.json", turn)

    def set_environment(self, output_directory: Path) -> None:
        self._run["appworld_output_directory"] = str(output_directory)
        self._save_run()

    def set_stage(self, stage: str) -> None:
        self._run["stage"] = stage
        self._save_run()

    def _close_turn(self, error: dict | None = None) -> None:
        self._turn.update(ended_at=_now(), duration_ms=_elapsed_ms(self._turn_start), error=error)
        self._save_turn()
        self._save_run()

    def finish(self, result: dict) -> None:
        evaluation = result["evaluation"]
        self._run.update(
            status="passed" if evaluation["success"] else "failed", stage="finished",
            ended_at=_now(), duration_ms=_elapsed_ms(self._started),
            answer=result["answer"], evaluation=evaluation,
        )
        self._save_run()

    def fail(self, error: BaseException, stage: str = "task") -> None:
        detail = _error(self._run["stage"] if stage == "task" else stage, error)
        if self._turn:
            if self._turn["error"]:
                detail = self._turn["error"]
            elif self._turn["ended_at"] is None:
                self._close_turn(detail)
        self._run.update(
            status="error", stage=detail["stage"], ended_at=_now(), duration_ms=_elapsed_ms(self._started),
            error=detail,
        )
        self._save_run()

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, name=None, metadata=None, tags=None, **kwargs
    ) -> None:
        node = (metadata or {}).get("langgraph_node")
        if name == node and node in {"assessment", "effect"} and TAG_HIDDEN not in (tags or []):
            self._nodes[run_id] = node
            self._descendants.add(run_id)
            if node == "assessment":
                self._turn_start = monotonic_ns()
                self._run["turn_count"] += 1
                self._turn = {
                    "turn": self._run["turn_count"], "started_at": _now(), "ended_at": None,
                    "duration_ms": None, "llm_calls": [], "decision": None,
                    "tool_execution": None, "state_changes": [], "error": None,
                }
                if self._run["turn_count"] == 1:
                    self._turn["initial_state"] = inputs
                self._save_turn()
                self._save_run()
            elif node == "effect":
                request, = inputs["messages"][-1].tool_calls
                self._turn["tool_execution"] = {
                    "id": request["id"], "name": request["name"], "args": request["args"],
                    "status": "started", "response": None,
                }
                self._save_turn()
        elif parent_run_id in self._descendants:
            self._descendants.add(run_id)

    def on_chain_end(self, outputs, *, run_id, **kwargs) -> None:
        self._descendants.discard(run_id)
        node = self._nodes.pop(run_id, None)
        if node is None:
            return
        turn = self._turn
        turn["state_changes"].append({"node": node, "update": outputs})
        message = outputs["messages"][-1]
        if node == "effect":
            execution = turn["tool_execution"]
            if execution["id"] != message.tool_call_id:
                raise ValueError("Tool response ID does not match the recorded request.")
            execution.update(status=message.status, response=message)
            self._close_turn()
            return
        if message.tool_calls:
            call, = message.tool_calls
            decision = {"type": call["name"], **call["args"]}
        else:
            decision = {"type": "finish", "answer": message.content}
        turn["decision"] = {"plan_update": outputs.get("plan"), "decision": decision}
        if decision["type"] == "finish":
            self._close_turn()
        else:
            self._save_turn()

    def on_chain_error(self, error, *, run_id, **kwargs) -> None:
        self._descendants.discard(run_id)
        node = self._nodes.pop(run_id, None)
        if node is None:
            return
        detail = _error(node, error)
        calls = self._turn["llm_calls"]
        if node == "assessment" and calls and calls[-1]["error"]:
            detail = calls[-1]["error"]
        if node == "effect" and self._turn["tool_execution"]:
            self._turn["tool_execution"].update(status="error", error=detail)
        self._close_turn(detail)

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, invocation_params=None, **kwargs
    ) -> None:
        if parent_run_id not in self._descendants:
            return
        params = invocation_params or {}
        model = params.get("model") or (metadata or {}).get("ls_model_name")
        call = {
            "run_id": str(run_id), "model": model, "started_at": _now(), "ended_at": None,
            "duration_ms": None,
            "input": {"model": model, "messages": messages[0], "tools": params.get("tools", []),
                      "tool_choice": params.get("tool_choice")},
            "output": None, "error": None, "metrics": call_metrics(model, None),
        }
        self._calls[run_id] = (call, monotonic_ns())
        self._metrics[run_id] = call["metrics"]
        self._turn["llm_calls"].append(call)
        self._save_turn()
        self._save_run()

    def _end_call(self, run_id: UUID, messages: list[BaseMessage], error: BaseException | None) -> None:
        active = self._calls.pop(run_id, None)
        if active is None:
            return
        call, started = active
        usage = None
        service_tier = None
        if messages:
            message = messages[0]
            call["output"] = message
            if len(messages) > 1:
                call["alternatives"] = messages[1:]
            call["model"] = message.response_metadata.get("model_name") or call["model"]
            usage = message.response_metadata.get("token_usage") or getattr(message, "usage_metadata", None)
            service_tier = message.response_metadata.get("service_tier")
        call.update(
            ended_at=_now(), duration_ms=_elapsed_ms(started),
            metrics=call_metrics(call["model"], usage, service_tier=service_tier),
            error=_error("model", error) if error is not None else None,
        )
        self._metrics[run_id] = call["metrics"]
        self._save_turn()
        self._save_run()

    def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        messages = [generation.message for batch in response.generations for generation in batch]
        self._end_call(run_id, messages, None)

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        message = getattr(error, "partial_message", None)
        self._end_call(run_id, [message] if message is not None else [], error)
