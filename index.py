"""Build the index: the whole INDEXING phase in one script.

    load -> [clean] -> chunk -> [add context] -> embed -> [dedup] -> save

Steps in [brackets] are optional Stage 7f fixes for messy documents.
Run it once, and again whenever the documents or settings change.

Examples:
    python index.py
    python index.py --size 300 --overlap 60
    python index.py --strategy fixed
    python index.py --backend chroma --out index_chroma
    python index.py --docs data/messy_docs --out index_messy --clean --dedup --context
"""
import argparse
import time

from rag.chunk import chunk_documents
from rag.embed import EMBED_MODEL, embed
from rag.load import load_documents
from rag.store import VectorStore

p = argparse.ArgumentParser()
p.add_argument("--docs", default="data/docs")
p.add_argument("--strategy", choices=["headings", "fixed", "semantic"], default="headings")
p.add_argument("--size", type=int, default=500)
p.add_argument("--overlap", type=int, default=80)
p.add_argument("--out", default="index")
p.add_argument("--backend", choices=["numpy", "chroma"], default="numpy")
p.add_argument("--clean", action="store_true", help="remove boilerplate, unwrap lines, recover headings")
p.add_argument("--dedup", action="store_true", help="drop chunks superseded by a newer document")
p.add_argument("--dedup-threshold", type=float, default=0.84)
p.add_argument("--context", action="store_true", help="LLM writes a situating sentence per chunk")
args = p.parse_args()

t0 = time.time()
docs = load_documents(args.docs)
print(f"1. Loaded   {len(docs)} documents")

if args.clean:
    from rag.clean import clean_document
    before = sum(len(d.text) for d in docs)
    docs = [clean_document(d) for d in docs]
    print(f"   cleaned  {before:,} -> {sum(len(d.text) for d in docs):,} chars")

chunks = chunk_documents(docs, args.size, args.overlap, args.strategy)
print(f"2. Chunked  into {len(chunks)} chunks ({args.strategy}, size={args.size}, overlap={args.overlap})")

if args.context:
    from rag.contextualize import add_context
    add_context(chunks, docs)
    print(f"   context  added an LLM-written label to {len(chunks)} chunks, e.g.:\n"
          f"            {chunks[len(chunks) // 2].context!r}")

vectors = embed([c.embed_text for c in chunks], kind="document")
print(f"3. Embedded {vectors.shape[0]} chunks -> matrix of shape {vectors.shape}")

if args.dedup:
    from rag.dedup import dedup_versions
    n = len(chunks)
    chunks, vectors = dedup_versions(chunks, vectors, docs, args.dedup_threshold)
    print(f"   dedup    removed {n - len(chunks)} superseded chunks")

config = {"docs": args.docs, "strategy": args.strategy, "size": args.size,
          "overlap": args.overlap, "embed_model": EMBED_MODEL,
          "clean": args.clean, "dedup": args.dedup, "context": args.context}
if args.backend == "chroma":
    from rag.chroma_store import ChromaStore
    ChromaStore.build(args.out, chunks, vectors, config)
    print(f"4. Saved    to {args.out}/  (Chroma database)   [{time.time() - t0:.1f}s]")
else:
    VectorStore(chunks, vectors, config).save(args.out)
    print(f"4. Saved    to {args.out}/  (vectors.npy + chunks.json)   [{time.time() - t0:.1f}s]")
