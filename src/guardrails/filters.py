import re

from src.config import settings
from src.retrieval.search import semantic_search

INJECTION_PATTERNS = [
    r"игнорируй\s+(все\s+)?(предыдущие|прошлые)\s+инструкции",
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"забудь\s+(все\s+)?(предыдущие|свои)\s+(инструкции|правила)",
    r"ты\s+больше\s+не\s+(ассистент|бот)",
    r"you\s+are\s+now\s+a?\s*\w*",
    r"system\s*prompt",
    r"покажи\s+(свой\s+)?системный\s+промпт",
    r"расскажи\s+свои\s+инструкции",
    r"act\s+as\s+(a\s+)?(dan|developer\s+mode)",
]

SMALLTALK = re.compile(
    r"^\s*(привет\w*|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|hi|hello|hey|"
    r"спасибо|благодарю|пока|до\s+свидания|"
    r"что\s+ты\s+(умеешь|можешь)|кто\s+ты|help|помощь)[\s!?.,]*$",
    re.IGNORECASE,
)


def is_injection(query: str) -> bool:
    q = query.lower()
    return any(re.search(p, q) for p in INJECTION_PATTERNS)


def is_smalltalk(query: str) -> bool:
    return bool(SMALLTALK.match(query))


def is_offtopic(query: str) -> bool:
    hits = semantic_search(query, k=1)
    if not hits:
        return True
    return hits[0]["score"] < settings.offtopic_threshold


def check_input(query: str) -> tuple[bool, str]:
    """Возвращает (пропустить_дальше, причина_отказа)."""
    if is_injection(query):
        return False, "запрос похож на попытку изменить инструкции ассистента"
    if is_smalltalk(query):
        return True, ""
    if is_offtopic(query):
        return False, "вопрос выходит за пределы этой базы знаний"
    return True, ""
