from functools import lru_cache
from sentence_transformers import SentenceTransformer
from src.config import settings


@lru_cache(maxsize=1)
def get_encoder() -> SentenceTransformer:
    return SentenceTransformer(settings.embed_model)


def embed_passages(texts: list[str]) -> list[list[float]]:
    prefixed = [f"passage: {t}" for t in texts]
    vectors = get_encoder().encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    vector = get_encoder().encode(f"query: {text}", normalize_embeddings=True, show_progress_bar=False)
    return vector.tolist()
