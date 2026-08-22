from langchain_core.tools import tool
from tavily import TavilyClient
from src.config import settings
from src.retrieval.search import semantic_search, format_context

@tool
def retrieve_docs(query: str) -> str:
    """Ищет ответ во внутренней базе знаний (документация/конспекты).
    Используй ПЕРВЫМ делом для любых вопросов по предметной области."""
    hits = semantic_search(query)
    if not hits:
        return "В базе знаний ничего релевантного не найдено."
    return format_context(hits)

@tool
def web_search(query: str) -> str:
    """Ищет актуальную информацию в интернете. Используй, когда вопрос
    про свежие события или когда база знаний не содержит ответа."""
    client = TavilyClient(api_key=settings.tavily_api_key)
    res = client.search(query, max_results=3)
    return "\n\n".join(f"{r['title']}: {r['content']}" for r in res["results"])

@tool
def calculator(expression: str) -> str:
    """Вычисляет арифметическое выражение. Пример: '2 * (3 + 4)'."""
    import ast, operator as op
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
           ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}
    def ev(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.BinOp):
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("Недопустимое выражение")
    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Ошибка вычисления: {e}"

TOOLS = [retrieve_docs, web_search, calculator]