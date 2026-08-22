from typing import Literal
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode
from langchain_core.messages import SystemMessage
from src.agent.tools import TOOLS
from src.agent.llm import get_llm
from src.config import settings
from src.guardrails.filters import check_input
from langchain_core.messages import AIMessage

def guardrail_node(state: MessagesState) -> dict:
    user_msg = state["messages"][-1].content
    ok, reason = check_input(user_msg)
    if not ok:
        # кладём готовый отказ и помечаем, что дальше идти не надо
        return {"messages": [AIMessage(content=f"Не могу помочь: {reason}")],
                "blocked": True}
    return {"blocked": False}

def route_after_guardrail(state) -> Literal["agent", "end"]:
    return "end" if state.get("blocked") else "agent"

SYSTEM_PROMPT = (
    "Ты — ассистент по базе знаний. Отвечай ТОЛЬКО на основе результатов "
    "инструмента retrieve_docs; если данных нет — используй web_search. "
    "Всегда указывай источники в формате [источник: файл#чанк]. "
    "Если ответа нет ни в базе, ни в вебе — честно скажи об этом."
)

# LLM с привязанными инструментами: модель сможет возвращать tool_calls
llm_with_tools = get_llm().bind_tools(TOOLS)

def agent_node(state: MessagesState) -> dict:
    """Нода-мозг: зовёт LLM. Системный промпт добавляем один раз в начало."""
    messages = state["messages"]
    if not messages or messages[0].type != "system":
        messages = [SystemMessage(content=SYSTEM_PROMPT), *messages]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}   # add_messages сам сделает append

def should_continue(state: MessagesState) -> Literal["tools", "end"]:
    """Условное ребро: есть tool_calls → идём в tools, иначе завершаем."""
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else "end"

def build_agent():
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))     # исполняет запрошенные вызовы

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue,
                                {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")             # петля think-act

    return graph.compile()

AGENT = build_agent()

def run_agent(question: str) -> str:
    result = AGENT.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": settings.recursion_limit},   # защита от бесконечного цикла
    )
    return result["messages"][-1].content