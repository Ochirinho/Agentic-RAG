from langchain_core.messages import SystemMessage, HumanMessage

from src.agent.graph import SYSTEM_PROMPT, get_llm_with_tools

CASES = [
    ("Как хранить ключи и настройки вне исходного кода?", "retrieve_docs"),
    ("Какая последняя версия библиотеки LangGraph вышла?", "web_search"),
    ("Посчитай 17*43+2", "calculator"),
    ("Привет", None),
]

llm = get_llm_with_tools()
for q, expected in CASES:
    r = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=q)])
    called = [c["name"] for c in (r.tool_calls or [])]
    got = called[0] if called else None
    mark = "OK  " if got == expected else "MISS"
    print(f"{mark} | {q[:45]:45} | ожидался: {expected or '—':14} | вызван: {got or '—'}")
