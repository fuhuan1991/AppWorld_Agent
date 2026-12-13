from typing import Annotated, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import add_messages
from typing_extensions import NotRequired, TypedDict


StepStatus = Literal["pending", "in_progress", "done"]


class AgentInput(TypedDict):
    instruction: str


class PlanStep(TypedDict):
    goal: str
    status: StepStatus


class AgentState(AgentInput):
    plan: NotRequired[list[PlanStep]]
    messages: Annotated[list[AIMessage | ToolMessage], add_messages]
