from functools import partial
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import Client
from langsmith.utils import get_env_var, tracing_is_enabled

from appworld_agent.agent.assessmentNode import (
    TASK_COMPLETE_FLAG, AssessmentError, assessment, create_assessment_output,
)
from appworld_agent.agent.effectNode import effect
from appworld_agent.agent.model import DEFAULT_MODEL_CONFIG, load_model, read_file_secret
from appworld_agent.agent.prompt import build_assessment_prompt
from appworld_agent.agent.state import AgentInput, AgentState
from appworld_agent.toolBox.toolbox import Toolbox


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
    flags = toolbox.feature_flags
    assessment_output_type = create_assessment_output(flags)
    system_prompt = build_assessment_prompt(flags)
    assessment_model = model.with_structured_output(assessment_output_type, method="function_calling")
    
    graph = StateGraph(AgentState, input=AgentInput)
    graph.add_node("assessment", partial(
        assessment, model=assessment_model, output_type=assessment_output_type, system_prompt=system_prompt,
    ))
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
