"""Stage 0 sanity check: are both Ollama models reachable?

RAG uses TWO different models:
  - an EMBEDDING model (nomic-embed-text): turns text into a vector of numbers
  - a CHAT model (llama3.2): reads a prompt and writes an answer
"""
import requests

OLLAMA = "http://localhost:11434"

# 1) Embedding model: text in, list of floats out.
r = requests.post(f"{OLLAMA}/api/embed",
                  json={"model": "nomic-embed-text", "input": "Hello, RAG!"})
r.raise_for_status()
vector = r.json()["embeddings"][0]
print(f"Embedding model OK -> vector with {len(vector)} numbers")
print(f"  first 5: {[round(x, 4) for x in vector[:5]]}")

# 2) Chat model: messages in, text out.
r = requests.post(f"{OLLAMA}/api/chat", json={
    "model": "llama3.2",
    "messages": [{"role": "user", "content": "Reply with exactly: ready"}],
    "stream": False,
})
r.raise_for_status()
print(f"Chat model OK -> {r.json()['message']['content'].strip()!r}")
