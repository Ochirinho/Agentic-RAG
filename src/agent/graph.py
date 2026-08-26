from functools import lru_cache
from typing import Literal

from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode

from src.agent.llm import get_llm
from src.agent.tools import TOOLS
from src.guardrails.filters import check_input
from src.config import settings

SYSTEM_PROMPT = """Ты ассистент по базе знаний технической документации FastAPI.

ПРАВИЛА:
1. На ЛЮБОЙ вопрос по документации ты ОБЯЗАН сначала вызвать инструмент retrieve_docs. Никогда не отвечай из собственных знаний.
2. Отвечай ТОЛЬКО на основе фрагментов, полученных от инструмента.
3. После каждого утверждения указывай источник в том виде, в каком он пришёл вместе с фрагментом.
4. Если в найденных фрагментах ответа нет — прямо скажи об этом, не придумывай.
5. Получив результат инструмента — сразу давай окончательный ответ, не вызывай инструмент повторно с тем же запросом.
"""


class State(MessagesState):
    blocked: bool = False


@lru_cache(maxsize=1)
def get_llm_with_tools():
    return get_llm().bind_tools(TOOLS)


def guardrail_node(state: State) -> dict:
    query = state["messages"][-1].content
    ok, reason = check_input(query)
    if not ok:
        return {"messages": [AIMessage(content=f"Не могу помочь: {reason}.")],
                "blocked": True}
    return {"blocked": False}


def route_after_guardrail(state: State) -> Literal["agent", "end"]:
    return "end" if state.get("blocked") else "agent"


def agent_node(state: State) -> dict:
    messages = state["messages"]
    if not messages or messages[0].type != "system":
        messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
    return {"messages": [get_llm_with_tools().invoke(messages)]}


def should_continue(state: State) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"


def build_agent():
    graph = StateGraph(State)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges("guardrail", route_after_guardrail,
                                {"agent": "agent", "end": END})
    graph.add_conditional_edges("agent", should_continue,
                                {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


@lru_cache(maxsize=1)
def get_agent():
    return build_agent()


def run_agent(question: str) -> str:
    result = get_agent().invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": settings.recursion_limit},
    )
    return result["messages"][-1].content