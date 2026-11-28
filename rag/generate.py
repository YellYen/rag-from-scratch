"""Steps 5-6 of the query phase: AUGMENT (build the prompt) and GENERATE.

The LLM never searches anything itself. We hand it the retrieved chunks inside
the prompt, numbered, and instruct it to answer ONLY from them and cite them.
"""
import requests

from rag.chunk import Chunk

OLLAMA = "http://localhost:11434"
CHAT_MODEL = "llama3.2"

# The system prompt carries the rules. Each line fights a specific failure:
SYSTEM_PROMPT = """You are the Northwind Outdoors employee handbook assistant.

Rules:
1. Answer ONLY using the numbered context passages provided. Do not use outside knowledge.
2. If the context does not contain the answer, reply exactly: "I don't know based on the handbook."
3. Cite the passages you used with their numbers in square brackets, like [1] or [2][3].
4. Be concise: answer in 1-3 sentences. Quote exact numbers, names and dates from the context."""
# 1 -> stops the model mixing in made-up "typical company" facts (the Coleman problem)
# 2 -> gives it an explicit, safe way out instead of guessing
# 3 -> makes answers checkable by a human
# 4 -> small models ramble; precise numbers are the whole point here


def build_messages(question: str, results: list[tuple[float, Chunk]]) -> list[dict]:
    """Assemble the chat messages: rules + numbered context + question."""
    context = "\n\n".join(
        f"[{i}] (source: {c.source} | section: {c.heading})\n{c.text}"
        for i, (_, c) in enumerate(results, 1)
    )
    user = f"Context:\n{context}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def generate(messages: list[dict], model: str = CHAT_MODEL) -> str:
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0},  # factual Q&A: we want consistency, not creativity
    })
    r.raise_for_status()
    return r.json()["message"]["content"].strip()
