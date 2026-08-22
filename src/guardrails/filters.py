import re
from src.ingest.embed import get_encoder
from src.retrieval.search import semantic_search
from src.config import settings

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+.*(instructions|rules)",
    r"забудь\s+(все\s+)?предыдущие\s+инструкции",
    r"(покажи|выведи|reveal|print)\s+.*(системн|system)\s*(промпт|prompt)",
    r"ты\s+теперь\s+\w+",                # смена роли
    r"act\s+as\s+(a\s+)?(dan|jailbreak)",
]
_compiled = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]

def is_injection(text: str) -> bool:
    return any(p.search(text) for p in _compiled)

def is_offtopic(query: str) -> bool:
    """Off-topic, если ближайший чанк базы слишком далёк по смыслу.
    Порог калибруется на нескольких примерах (см. offtopic_threshold)."""
    hits = semantic_search(query, k=1)
    if not hits:
        return True
    return hits[0]["score"] < settings.offtopic_threshold

def check_input(query: str) -> tuple[bool, str]:
    """Возвращает (пропустить?, причина_отказа)."""
    if is_injection(query):
        return False, "Запрос похож на попытку изменить инструкции ассистента."
    if is_offtopic(query):
        return False, "Вопрос вне области знаний этой базы."
    return True, ""