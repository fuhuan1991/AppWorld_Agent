import json

from langchain_core.messages import ToolMessage

from appworld_agent.agent.assessmentNode import AssessmentError
from appworld_agent.agent.state import AgentState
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
    if toolbox.feature_flags.keyword_tool_search:
        tools["tool_search"] = toolbox.tool_search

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
