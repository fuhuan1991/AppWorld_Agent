import json
from typing import Any, Literal
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Extra, Field, ValidationError, constr, create_model, validator

from appworld_agent.agent.prompt import ASSESSMENT_PROMPT
from appworld_agent.agent.state import AgentState, StepStatus
from appworld_agent.feature_flags import FeatureFlags


COMPLETE_TASK_API = "supervisor.complete_task"
TASK_COMPLETE_FLAG = "task_complete"
NonemptyText = constr(strict=True, strip_whitespace=True, min_length=1)


class AssessmentError(RuntimeError):
    """Assessment cannot safely choose or apply a decision."""


class OutputModel(BaseModel, extra=Extra.forbid):
    """Reject unexpected fields in an assessment response."""


class PlanEntry(OutputModel):
    goal: NonemptyText
    status: StepStatus


class ListApps(OutputModel):
    """List the available apps."""

    type: Literal["list_apps"]


class ListTools(OutputModel):
    """List the tools provided by one app."""

    type: Literal["list_tools"]
    app_name: NonemptyText


ToolName = constr(strict=True, regex=r"^[^.\s]+\.[^.\s]+$")


class DescribeTool(OutputModel):
    """Read the documentation for an app.api tool."""

    type: Literal["get_tool_description"]
    tool_name: ToolName


class CallTool(OutputModel):
    """Invoke an app.api tool with its documented arguments."""

    type: Literal["call_tool"]
    tool_name: ToolName
    arguments: dict[str, Any]

    @validator("arguments", pre=True)
    def require_object(cls, value):
        if not isinstance(value, dict):
            raise ValueError("API arguments must be a JSON object.")
        return value


class FinishDecision(OutputModel):
    """Return the final answer after AppWorld accepts the completion report."""

    type: Literal["finish"]
    answer: NonemptyText


class ToolQuery(OutputModel):
    """Find one capability, optionally within a single app."""

    app_name: NonemptyText | None = None
    keywords: list[NonemptyText] = Field(min_items=1, max_items=12)


class ToolSearch(OutputModel):
    """Search available tools and their parameters for one or more goals."""

    type: Literal["tool_search"]
    queries: list[ToolQuery] = Field(min_items=1, max_items=8)


class _AssessmentBase(OutputModel):
    """Submit the plan revision and exactly one decision for this turn."""

    plan_update: list[PlanEntry] | None = Field(
        default=None, min_items=1,
        description="The complete revised plan. Omit when the current plan needs no change.",
    )


def create_assessment_output(flags: FeatureFlags) -> type[_AssessmentBase]:
    """Expose only enabled decisions under a stable function name."""
    decisions = ListApps | ListTools | DescribeTool | CallTool | FinishDecision
    if flags.keyword_tool_search:
        decisions |= ToolSearch

    return create_model(
        "AssessmentOutput",
        __base__=_AssessmentBase,
        __module__=__name__,
        decision=(decisions, ...),
    )


def _check_last_exchange(messages: list[AIMessage | ToolMessage]) -> bool:
    """Validate the latest tool response and identify an accepted completion report."""

    if not messages:
        return False
    
    response = messages[-1]
    if not isinstance(response, ToolMessage):
        raise AssessmentError("Expected a tool response before the next assessment.")
    
    if len(messages) < 2 or not isinstance(messages[-2], AIMessage):
        raise AssessmentError("Tool response has no preceding request.")
    
    calls = messages[-2].tool_calls
    if len(calls) != 1 or calls[0]["id"] != response.tool_call_id:
        raise AssessmentError("Tool response does not match the preceding request.")

    call = calls[0]
    args = call["args"]
    if call["name"] != "call_tool" or args.get("tool_name") != COMPLETE_TASK_API:
        return False
    
    parameters = args.get("arguments")
    if not isinstance(parameters, dict):
        raise AssessmentError("Completion report request has invalid arguments.")
    return response.status == "success" and parameters.get("status", "success") == "success"


def assessment(
    state: AgentState, *, model: Runnable, output_type: type[_AssessmentBase],
    system_prompt: str = ASSESSMENT_PROMPT,
) -> dict:
    messages = state["messages"]
    reported = _check_last_exchange(messages)
    history = []

    for message in messages:
        if isinstance(message, AIMessage):
            history.append({
                "role": "assistant", "tool_calls": message.tool_calls, "content": message.content,
            })
        else:
            history.append({
                "role": "tool", "tool_call_id": message.tool_call_id,
                "status": message.status, "content": message.content,
            })

    context = {"instruction": state["instruction"], "plan": state.get("plan"), "messages": history}
    prompt = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=json.dumps(context, ensure_ascii=False)),
    ]

    try:
        output = model.invoke(prompt)
    except (OutputParserException, ValidationError, KeyError) as exc:
        raise AssessmentError(f"Invalid assessment output: {exc}") from exc
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        detail = f"HTTP {status}" if status else type(exc).__name__
        raise AssessmentError(f"Assessment model request failed ({detail}).") from exc

    if not isinstance(output, output_type):
        raise AssessmentError("Invalid assessment output: expected an AssessmentOutput function call.")

    update = {}
    if output.plan_update is not None:
        update["plan"] = [step.dict() for step in output.plan_update]
    elif not state.get("plan"):
        raise AssessmentError("The first assessment must create a plan.")

    decision = output.decision
    if isinstance(decision, FinishDecision):
        if not reported:
            raise AssessmentError("Cannot finish without a successful completion report.")
        
        message = AIMessage(content=decision.answer, additional_kwargs={TASK_COMPLETE_FLAG: True})
    else:
        if reported:
            raise AssessmentError("Expected a final answer after the successful completion report.")
        
        call = {
            "id": uuid4().hex,
            "name": decision.type,
            "args": decision.dict(exclude={"type"}),
        }
        message = AIMessage(content="", tool_calls=[call])

    update["messages"] = [message]
    return update
