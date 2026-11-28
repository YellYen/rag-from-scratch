"""Step 3 of indexing: EMBED.

Turn text into vectors (lists of numbers) whose DIRECTION captures meaning.
Texts that mean similar things point in similar directions, which we measure
with cosine similarity.

We use nomic-embed-text running locally in Ollama (768 numbers per text).
"""
import numpy as np
import requests

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

# nomic-embed-text was trained with these task prefixes, and works best when
# you use them: documents and questions are phrased differently, and the
# prefix tells the model which side of the search each text is on.
# (Other embedding models have their own conventions, or none - check the model card.)
PREFIX = {"document": "search_document: ", "query": "search_query: "}


def embed(texts: list[str], kind: str = "document", batch_size: int = 32) -> np.ndarray:
    """Embed a list of texts. Returns an array of shape (len(texts), 768).

    Every row is normalized to length 1, so the cosine similarity of two rows
    is simply their dot product (see cosine() below).
    """
    vectors = []
    for i in range(0, len(texts), batch_size):          # send in batches
        batch = [PREFIX[kind] + t for t in texts[i:i + batch_size]]
        r = requests.post(f"{OLLAMA}/api/embed",
                          json={"model": EMBED_MODEL, "input": batch})
        r.raise_for_status()
        vectors.extend(r.json()["embeddings"])

    arr = np.array(vectors, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)  # normalize rows


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two normalized vectors: 1 = same direction, ~0 = unrelated."""
    return float(np.dot(a, b))
