"""Stage 7a: the same vector store, backed by a real vector database (Chroma).

Same interface as rag/store.py (search(query_vector, k) -> [(score, Chunk)]),
so nothing else in the pipeline has to change. What Chroma adds over our
NumPy version:

  - an HNSW index: approximate nearest-neighbour search that stays fast at
    millions of vectors (our NumPy version compares against every row)
  - incremental updates: add/delete chunks without rebuilding everything
  - metadata filters: e.g. only search chunks where source == "02_expenses.md"
  - storage handled for you (a SQLite file + index files in the folder)

We still compute embeddings ourselves with nomic-embed-text and hand them to
Chroma, so retrieval quality should be identical to the NumPy store.
"""
from pathlib import Path

import chromadb
import numpy as np

from rag.chunk import Chunk

COLLECTION = "handbook"


class ChromaStore:
    def __init__(self, folder: str):
        self.client = chromadb.PersistentClient(path=folder)
        # "hnsw:space": "cosine" -> Chroma returns cosine DISTANCE (1 - similarity)
        self.collection = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

    # ---- building ------------------------------------------------------
    @classmethod
    def build(cls, folder: str, chunks: list[Chunk], vectors: np.ndarray, config: dict):
        client = chromadb.PersistentClient(path=folder)
        if COLLECTION in [c.name for c in client.list_collections()]:
            client.delete_collection(COLLECTION)          # rebuild from scratch
        client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", **config})
        store = cls(folder)
        store.collection.add(
            ids=[c.id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "heading": c.heading} for c in chunks],
        )
        return store

    # ---- querying ------------------------------------------------------
    @property
    def config(self) -> dict:
        return {k: v for k, v in (self.collection.metadata or {}).items()
                if not k.startswith("hnsw:")}

    @property
    def chunks(self) -> list[Chunk]:
        data = self.collection.get()
        return [Chunk(i, m["source"], m["heading"], d)
                for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]

    def search(self, query_vector: np.ndarray, k: int = 5,
               where: dict | None = None) -> list[tuple[float, Chunk]]:
        """Top k chunks as (score, chunk). `where` filters on metadata,
        e.g. {"source": "02_expenses.md"}."""
        res = self.collection.query(query_embeddings=[query_vector.tolist()],
                                    n_results=k, where=where)
        return [(1 - dist, Chunk(i, m["source"], m["heading"], d))   # distance -> similarity
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                         res["metadatas"][0], res["distances"][0])]


def load_store(folder: str = "index"):
    """Open whichever kind of index lives in `folder`."""
    if (Path(folder) / "chroma.sqlite3").exists():
        return ChromaStore(folder)
    from rag.store import VectorStore
    return VectorStore.load(folder)
