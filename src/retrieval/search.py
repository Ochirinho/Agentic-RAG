import chromadb
from functools import lru_cache
from src.config import settings
from src.ingest.embed import embed_query

@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_collection(settings.collection_name)

def semantic_search(query: str, k: int | None = None) -> list[dict]:
    k = k or settings.top_k
    qvec = embed_query(query)
    res = get_collection().query(
        query_embeddings=[qvec],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "chunk": meta["chunk"],
            "score": 1 - dist,        # cosine distance -> similarity
        })
    return hits

def format_context(hits: list[dict]) -> str:
    """Собираем контекст с явными метками источников для цитирования."""
    blocks = []
    for h in hits:
        blocks.append(f"[источник: {h['source']}#{h['chunk']}]\n{h['text']}")
    return "\n\n---\n\n".join(blocks)