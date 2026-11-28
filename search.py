"""Search the index: the RETRIEVAL half of the query phase (no LLM yet).

Examples:
    python search.py "How much can I spend on a hotel in London?"
    python search.py "security hotline" --k 3 --mode bm25
    python search.py "How much does NW-TNT-0215 cost?" --compare   # all 3 modes side by side
    python search.py "Who do I contact?" --source 06_it_security.md
"""
import argparse
import time

from rag.chroma_store import load_store
from rag.retrieve import MODES, Retriever

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--k", type=int, default=5, help="how many chunks to return")
p.add_argument("--mode", choices=MODES, default="hybrid")
p.add_argument("--compare", action="store_true", help="show vector vs bm25 vs hybrid")
p.add_argument("--rerank", action="store_true", help="LLM re-ranking of the top 10")
p.add_argument("--full", action="store_true", help="print full chunk text")
p.add_argument("--source", help="only search this file, e.g. 02_expenses.md")
p.add_argument("--index", default="index")
args = p.parse_args()

retriever = Retriever(load_store(args.index))
where = {"source": args.source} if args.source else None
print(f"Q: {args.question}\n")

if args.compare:
    for mode in MODES:
        results = retriever.search(args.question, k=args.k, mode=mode, where=where)
        print(f"--- {mode} ---")
        for rank, (score, c) in enumerate(results, 1):
            print(f"{rank}. {score:7.3f}  {c.heading.split(' > ', 1)[-1][:75]}")
        print()
else:
    t0 = time.time()
    results = retriever.search(args.question, k=args.k, mode=args.mode, where=where,
                               rerank=args.rerank)
    print(f"(mode={args.mode}{' +rerank' if args.rerank else ''}, "
          f"{1000 * (time.time() - t0):.0f} ms)\n")
    for rank, (score, c) in enumerate(results, 1):
        text = c.text if args.full else c.text.replace("\n", " ")[:160] + ("…" if len(c.text) > 160 else "")
        print(f"{rank}. {score:.3f}  [{c.id}]  {c.heading}")
        print(f"   {text}\n")
