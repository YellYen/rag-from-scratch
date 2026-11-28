"""Stage 1: what happens when you ask an LLM about YOUR documents without RAG?

Northwind Outdoors is fictional, so llama3.2 has never seen its handbook.
Watch for: made-up numbers stated confidently, or generic non-answers.
The correct answers (from data/docs/) are printed next to each one.

Usage:
    python no_rag_demo.py                      # run the built-in questions
    python no_rag_demo.py "your own question"  # ask anything
"""
import sys
import requests

OLLAMA = "http://localhost:11434"

QUESTIONS = [
    ("How many PTO days does a Northwind Outdoors employee get in their 4th year?",
     "22 days (years 3-5)  [01_time_off.md]"),
    ("What is the hotel cap per night in London for Northwind Outdoors employees?",
     "$325 (high-cost city)  [02_expenses.md]"),
    ("How much does the Northwind Ridgeline 2 tent weigh?",
     "1.6 kg  [03_products.md]"),
    ("What is the security hotline extension at Northwind Outdoors?",
     "4357 (HELP)  [06_it_security.md]"),
]


def ask(question: str) -> str:
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": "llama3.2",
        "messages": [{"role": "user", "content": question}],
        "stream": False,
        "options": {"temperature": 0},  # deterministic, so reruns match
    })
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(ask(" ".join(sys.argv[1:])))
        sys.exit()

    for question, truth in QUESTIONS:
        print("=" * 70)
        print(f"Q: {question}")
        print(f"\nLLM (no RAG):\n{ask(question)}")
        print(f"\nACTUAL ANSWER: {truth}\n")
