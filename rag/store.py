"""Step 4: the VECTOR STORE.

Under the hood, a "vector database" is: a big table of vectors, the original
chunks next to them, and a function that finds the rows closest to a query.

Ours is exactly that, in ~40 lines:
  - vectors: a NumPy matrix, one row per chunk  (shape: n_chunks x 768)
  - chunks:  a list of Chunk objects, same order as the rows
  - search:  one matrix multiplication gives the similarity to EVERY chunk,
             then we sort and keep the top k.

This is "brute force" (exact) search. It's instant for thousands of chunks.
Real vector DBs add approximate indexes (e.g. HNSW) so it stays fast at millions.
"""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from rag.chunk import Chunk


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, config: dict | None = None):
        assert len(chunks) == len(vectors), "one vector per chunk"
        self.chunks = chunks
        self.vectors = vectors          # rows are normalized (length 1)
        self.config = config or {}      # how the index was built (for reference)

    def search(self, query_vector: np.ndarray, k: int = 5,
               where: dict | None = None) -> list[tuple[float, Chunk]]:
        """Return the k most similar chunks as (score, chunk), best first.
        `where` filters on chunk fields, e.g. {"source": "02_expenses.md"}."""
        scores = self.vectors @ query_vector     # cosine similarity with every chunk
        if where:                                # filtered-out chunks can never win
            keep = np.array([all(getattr(c, f) == v for f, v in where.items())
                             for c in self.chunks])
            scores = np.where(keep, scores, -np.inf)
        top = np.argsort(-scores)[:k]            # indices of the k highest scores
        top = [i for i in top if np.isfinite(scores[i])]
        return [(float(scores[i]), self.chunks[i]) for i in top]

    # ---- persistence: so we embed once, then search many times ----------
    def save(self, folder: str = "index"):
        path = Path(folder)
        path.mkdir(exist_ok=True)
        np.save(path / "vectors.npy", self.vectors)
        (path / "chunks.json").write_text(json.dumps(
            {"config": self.config, "chunks": [asdict(c) for c in self.chunks]}, indent=2))

    @classmethod
    def load(cls, folder: str = "index") -> "VectorStore":
        path = Path(folder)
        if not (path / "vectors.npy").exists():
            raise FileNotFoundError(f"No index in '{folder}/'. Run: python index.py")
        data = json.loads((path / "chunks.json").read_text())
        chunks = [Chunk(**c) for c in data["chunks"]]
        return cls(chunks, np.load(path / "vectors.npy"), data["config"])
