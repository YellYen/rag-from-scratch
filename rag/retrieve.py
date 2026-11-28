"""Stage 7b: one retriever, three modes.

  vector  - embeddings only (what we had through Stage 7a)
  bm25    - keywords only
  hybrid  - run BOTH, then merge the two rankings with Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF)
----------------------------
The two methods' scores are on different scales (cosine ~0.4-0.8, BM25 0-20+),
so you can't just add them. RRF ignores the scores and uses only RANKS:

    fused_score(chunk) = sum over lists of  1 / (60 + rank in that list)

A chunk ranked #1 by one method and #3 by the other beats a chunk ranked #1
by only one of them. Agreement wins; being found by either still counts.
(60 is the conventional constant; it stops rank 1 from dominating everything.)
"""
from collections import defaultdict

import numpy as np

from rag.bm25 import BM25
from rag.chunk import Chunk
from rag.embed import embed

RRF_K = 60
MODES = ["vector", "bm25", "hybrid"]


class Retriever:
    def __init__(self, store):
        self.store = store
        self.chunks = store.chunks
        # BM25 is built in memory from the stored chunks: instant at this size.
        self.bm25 = BM25([c.embed_text for c in self.chunks])

    def vector_search(self, question: str, n: int, where=None) -> list[tuple[float, Chunk]]:
        return self.store.search(embed([question], kind="query")[0], k=n, where=where)

    def keyword_search(self, question: str, n: int, where=None) -> list[tuple[float, Chunk]]:
        scores = self.bm25.scores(question)
        if where:
            keep = np.array([all(getattr(c, f) == v for f, v in where.items()) for c in self.chunks])
            scores = np.where(keep, scores, 0)
        top = np.argsort(-scores)[:n]
        return [(float(scores[i]), self.chunks[i]) for i in top if scores[i] > 0]

    def search(self, question: str, k: int = 5, mode: str = "hybrid",
               pool: int = 20, where=None, rerank: bool = False,
               rerank_pool: int = 10) -> list[tuple[float, Chunk]]:
        if rerank:
            # Stage 7c: retrieve a wider candidate list, let the re-ranker re-sort it
            from rag.rerank import rerank as rerank_fn
            candidates = self.search(question, max(k, rerank_pool), mode, pool, where)
            return rerank_fn(question, candidates)[:k]

        if mode == "vector":
            return self.vector_search(question, k, where)
        if mode == "bm25":
            return self.keyword_search(question, k, where)

        # hybrid: take a bigger pool from each method, fuse, keep the top k
        pool = max(pool, k)
        fused: dict[str, float] = defaultdict(float)
        by_id: dict[str, Chunk] = {}
        for results in (self.vector_search(question, pool, where),
                        self.keyword_search(question, pool, where)):
            for rank, (_, chunk) in enumerate(results, 1):
                fused[chunk.id] += 1 / (RRF_K + rank)
                by_id[chunk.id] = chunk
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(fused[i], by_id[i]) for i in best]
