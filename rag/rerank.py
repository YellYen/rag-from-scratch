"""Stage 7c: RE-RANKING.

Retrieval (vector / BM25 / hybrid) is fast because it never looks at the
question and a chunk TOGETHER: chunks were embedded in advance, and the
question is embedded on its own. That's why it misses details like
"London -> high-cost city".

A re-ranker does the slow, careful thing, but only on a short list:

    retrieve 10 candidates cheaply  ->  re-ranker reads (question, chunk)
    pairs one at a time and scores each  ->  re-sort  ->  keep the top k

Production systems usually use a CROSS-ENCODER here: a small model trained
specifically to score (question, passage) pairs (e.g. bge-reranker,
ms-marco-MiniLM, Cohere Rerank, Voyage rerank). We use llama3.2 as an
"LLM judge" instead, so we need no new downloads. Same idea, slower and
noisier than a purpose-built cross-encoder.
"""
import re
from concurrent.futures import ThreadPoolExecutor

from rag.chunk import Chunk
from rag.generate import generate

PROMPT = """Rate how useful this passage is for answering the question.

Question: {question}

Passage ({heading}):
{text}

Score from 0 to 10:
10 = the passage directly contains the answer
5  = related topic, but not the answer
0  = unrelated
Reply with ONLY the number."""


def score_pair(question: str, chunk: Chunk) -> float:
    reply = generate([{"role": "user", "content": PROMPT.format(
        question=question, heading=chunk.heading, text=chunk.text)}])
    match = re.search(r"\d+(\.\d+)?", reply)
    return min(float(match.group()), 10.0) if match else 0.0


def rerank(question: str, candidates: list[tuple[float, Chunk]],
           workers: int = 4) -> list[tuple[float, Chunk]]:
    """Re-score every candidate with the LLM and sort best-first.

    Ties keep the retriever's original order (Python's sort is stable),
    so retrieval still acts as the tie-breaker.
    """
    chunks = [c for _, c in candidates]
    with ThreadPoolExecutor(workers) as pool:        # score several pairs at once
        scores = list(pool.map(lambda c: score_pair(question, c), chunks))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [(scores[i], chunks[i]) for i in order]
