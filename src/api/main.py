from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from src.agent.graph import run_agent
from src.retrieval.search import get_collection, get_encoder

class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # прогреваем тяжёлое один раз на старте, а не на каждом запросе
    get_encoder()
    get_collection()
    yield

app = FastAPI(title="Agentic RAG", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok", "docs_indexed": get_collection().count()}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    return ChatResponse(answer=run_agent(req.question))