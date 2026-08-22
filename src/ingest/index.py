import chromadb
from pathlib import Path
from src.config import settings
from src.ingest.chunk import split_text
from src.ingest.embed import embed_passages

def build_index(docs_dir: str = "./data/corpus") -> int:
    client = chromadb.PersistentClient(path=settings.chroma_path)

    # пересоздаём, чтобы не было дублей ids при повторном запуске
    try:
        client.delete_collection(settings.collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=settings.collection_name,
        configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "max_neighbors": 32}},
        embedding_function=None,          # эмбеддинги считаем сами
    )

    ids, documents, metadatas, embeddings = [], [], [], []
    for path in Path(docs_dir).rglob("*.md"):        # + .txt по желанию
        text = path.read_text(encoding="utf-8")
        chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
        vecs = embed_passages(chunks)
        for j, (chunk, vec) in enumerate(zip(chunks, vecs)):
            ids.append(f"{path.name}::{j}")
            documents.append(chunk)
            metadatas.append({"source": path.name, "chunk": j})   # только плоские значения!
            embeddings.append(vec)

    # батчем, не в цикле
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    return collection.count()

if __name__ == "__main__":
    print("indexed chunks:", build_index())