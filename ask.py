"""The complete RAG pipeline: ask a question, get a cited answer.

    question -> embed -> retrieve top k -> build prompt -> LLM -> answer + sources

Examples:
    python ask.py "How much can I spend on a hotel in London?"
    python ask.py "What's the security hotline?" --show-chunks
    python ask.py "How much does NW-TNT-0215 cost?" --show-prompt
    python ask.py "How many PTO days in year 4?" --no-rag      # compare: LLM alone
    python ask.py                                               # interactive mode
"""
import argparse

from rag.chroma_store import load_store
from rag.generate import build_messages, generate
from rag.retrieve import MODES, Retriever

p = argparse.ArgumentParser()
p.add_argument("question", nargs="?", help="omit for interactive mode")
p.add_argument("--k", type=int, default=5, help="chunks to retrieve")
p.add_argument("--show-chunks", action="store_true", help="print the retrieved chunks")
p.add_argument("--show-prompt", action="store_true", help="print the exact prompt sent to the LLM")
p.add_argument("--no-rag", action="store_true", help="ask the LLM with no context at all")
p.add_argument("--mode", choices=MODES, default="hybrid", help="retrieval mode")
p.add_argument("--rerank", action="store_true", help="LLM re-ranking of the top 10")
p.add_argument("--index", default="index")
args = p.parse_args()

retriever = Retriever(load_store(args.index))


def answer(question: str):
    if args.no_rag:
        print(generate([{"role": "user", "content": question}]))
        return

    # 1. RETRIEVE
    results = retriever.search(question, k=args.k, mode=args.mode, rerank=args.rerank)
    if args.show_chunks:
        print("--- retrieved chunks ---")
        for i, (score, c) in enumerate(results, 1):
            print(f"[{i}] {score:.3f} {c.id} | {c.heading}")
        print()

    # 2. AUGMENT
    messages = build_messages(question, results)
    if args.show_prompt:
        print("--- prompt ---")
        for m in messages:
            print(f"<{m['role']}>\n{m['content']}\n")

    # 3. GENERATE
    print(generate(messages))

    # Sources legend, so [n] citations can be checked
    print("\nSources:")
    for i, (_, c) in enumerate(results, 1):
        print(f"  [{i}] {c.source} › {c.heading.split(' > ', 1)[-1]}")


if args.question:
    answer(args.question)
else:
    print("Ask about the Northwind handbook (Ctrl+C or empty line to quit).")
    while q := input("\n> ").strip():
        answer(q)
