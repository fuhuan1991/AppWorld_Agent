import json
from functools import partial
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import Client
from langsmith.utils import get_env_var, tracing_is_enabled

from appworld_agent.agent.assessment import TASK_COMPLETE_FLAG, AssessmentError, AssessmentOutput, assessment
from appworld_agent.agent.model import DEFAULT_MODEL_CONFIG, load_model, read_file_secret
from appworld_agent.agent.state import AgentInput, AgentState
from appworld_agent.toolBox.toolbox import Toolbox


def effect(state: AgentState, *, toolbox: Toolbox) -> dict:
    """Execute the requested tool once and return its matching response."""
    message = state["messages"][-1]
    call, = message.tool_calls
    call_id = call["id"]

    if not call_id:
        raise AssessmentError("Tool request must have a call ID.")

    tools = {
        "list_apps": toolbox.list_apps,
        "list_tools": toolbox.list_tools,
        "get_tool_description": toolbox.get_tool_description,
        "call_tool": toolbox.call_tool,
    }
    
    try:
        name = call["name"]
        if name not in tools:
            raise ValueError(f"Unknown toolbox action: {name}")
        result = tools[name](**call["args"])
    except Exception as exc:
        response = ToolMessage(
            content=f"{type(exc).__name__}: {exc}", tool_call_id=call_id, status="error"
        )
    else:
        try:
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError, RecursionError) as exc:
            content = f"Tool ran, but its result could not be serialized: {exc}"
            response = ToolMessage(content=content, tool_call_id=call_id, status="error")
        else:
            response = ToolMessage(content=content, tool_call_id=call_id, status="success")
    return {"messages": [response]}


def _after_assessment(state: AgentState) -> str:
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], AIMessage):
        raise AssessmentError("Assessment must produce an AIMessage.")
    
    message = messages[-1]
    complete = message.additional_kwargs.get(TASK_COMPLETE_FLAG) is True

    if len(message.tool_calls) == 1 and not message.invalid_tool_calls and not complete:
        return "effect"
    
    if complete and not message.tool_calls and not message.invalid_tool_calls:
        return END
    
    raise AssessmentError("Assessment must request one tool or explicitly finish.")


def build_graph(
    model: BaseChatModel | None = None, *, toolbox: Toolbox, config_path: Path = DEFAULT_MODEL_CONFIG
) -> CompiledStateGraph:
    if model is None:
        model = load_model(config_path)
    assessment_model = model.with_structured_output(AssessmentOutput, method="function_calling")
    graph = StateGraph(AgentState, input=AgentInput)
    graph.add_node("assessment", partial(assessment, model=assessment_model))
    graph.add_node("effect", partial(effect, toolbox=toolbox))
    graph.add_edge(START, "assessment")
    graph.add_conditional_edges("assessment", _after_assessment, ["effect", END])
    graph.add_edge("effect", "assessment")
    compiled = graph.compile()
    if tracing_is_enabled() is True and not get_env_var("API_KEY"):
        api_key = read_file_secret(config_path, "LANGSMITH_API_KEY")
        if api_key:
            tracer = LangChainTracer(client=Client(api_key=api_key))
            return compiled.with_config(callbacks=[tracer])
    return compiled
