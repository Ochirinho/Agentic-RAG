import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from src.ingest.embed import get_encoder
from src.retrieval.search import get_collection
from src.agent.graph import run_agent, get_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    question: str = Field(..., description="Вопрос пользователя")


class ChatResponse(BaseModel):
    answer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Прогрев: модель эмбеддингов (~1.1 ГБ) и коллекция Chroma грузятся один раз
    # при старте, а не на первом запросе пользователя.
    logger.info("warming up encoder and collection...")
    t0 = time.perf_counter()
    get_encoder()
    count = get_collection().count()
    get_agent()
    logger.info("ready in %.1fs, chunks in collection: %d", time.perf_counter() - t0, count)
    yield
    logger.info("shutting down")


app = FastAPI(
    title="Agentic RAG API",
    description="Агент с поиском по базе знаний, веб-поиском и калькулятором",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    try:
        count = get_collection().count()
    except Exception:
        logger.exception("health check failed")
        raise HTTPException(503, "База знаний недоступна")
    return {"status": "ok", "chunks": count}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    q = req.question.strip()
    if not q:
        raise HTTPException(400, "Пустой вопрос")
    if len(q) > 2000:
        raise HTTPException(413, "Вопрос слишком длинный")

    t0 = time.perf_counter()
    try:
        answer = run_agent(q)
    except GraphRecursionError:
        logger.warning("recursion limit hit: %s", q[:80])
        raise HTTPException(503, "Не удалось найти ответ за отведённое число шагов")
    except Exception as e:
        msg = str(e).lower()
        if "rate_limit" in msg:
            logger.warning("provider rate limit: %s", q[:80])
            raise HTTPException(429, "Превышен лимит запросов к модели, попробуйте позже")
        if "403" in msg or "permission" in msg or "access denied" in msg:
            logger.warning("provider unreachable: %s", q[:80])
            raise HTTPException(502, "Провайдер модели недоступен")
        logger.exception("agent failed")
        raise HTTPException(500, "Внутренняя ошибка агента")

    logger.info("answered in %.1fs: %s", time.perf_counter() - t0, q[:80])
    return ChatResponse(answer=answer)