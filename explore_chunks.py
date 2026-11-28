"""Stage 2 playground: see how chunking settings change the chunks.

Examples:
    python explore_chunks.py                                  # defaults: headings, 500/80
    python explore_chunks.py --strategy fixed                 # naive cutting, compare!
    python explore_chunks.py --size 200 --overlap 40          # small chunks
    python explore_chunks.py --size 1500                      # big chunks
    python explore_chunks.py --source 02_expenses.md --show 99   # one file, all chunks
"""
import argparse
import statistics

from rag.chunk import chunk_documents
from rag.load import load_documents

p = argparse.ArgumentParser()
p.add_argument("--strategy", choices=["headings", "fixed"], default="headings")
p.add_argument("--size", type=int, default=500, help="max characters per chunk")
p.add_argument("--overlap", type=int, default=80, help="characters shared between neighbours")
p.add_argument("--source", help="only show chunks from this file")
p.add_argument("--show", type=int, default=5, help="how many chunks to print")
args = p.parse_args()

docs = load_documents()
chunks = chunk_documents(docs, args.size, args.overlap, args.strategy)

lengths = [len(c.text) for c in chunks]
print(f"Loaded {len(docs)} documents ({sum(len(d.text) for d in docs):,} characters)")
print(f"Strategy={args.strategy} size={args.size} overlap={args.overlap}")
print(f"-> {len(chunks)} chunks | length min {min(lengths)}, "
      f"median {int(statistics.median(lengths))}, max {max(lengths)}\n")

shown = [c for c in chunks if not args.source or c.source == args.source]
for c in shown[:args.show]:
    print("─" * 70)
    print(f"[{c.id}]  heading: {c.heading or '(none)'}  ({len(c.text)} chars)")
    print("─" * 70)
    print(c.text)
    print()
if len(shown) > args.show:
    print(f"... {len(shown) - args.show} more (use --show N)")
