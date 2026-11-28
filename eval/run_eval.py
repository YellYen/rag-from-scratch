"""Stage 6: measure the RAG system instead of eyeballing it.

Scores the two failure points SEPARATELY:

  RETRIEVAL   Did the chunk(s) containing the answer make it into the top k?
              Each question lists "evidence" snippets copied from the docs.
              A retrieved chunk "hits" if its text contains the snippet.
              (Matching on text, not chunk ids, keeps the test valid when
              you change chunk size or strategy and every id changes.)
              -> recall@1/3/5/10 and MRR (mean of 1/rank of the first hit)

  GENERATION  Is the final answer right?
              Answerable: every "must_include" string appears in the answer.
              Unanswerable: the answer says "I don't know".

Each question then gets a diagnosis: ok / retrieval-miss / generation-miss /
false-refusal / hallucination, so you know WHICH part to fix.

Examples (run from the project root):
    python eval/run_eval.py                      # full eval, k=5
    python eval/run_eval.py --retrieval-only     # fast: no LLM calls
    python eval/run_eval.py --k 3 -v             # show wrong answers
    python eval/run_eval.py --index index_fixed  # evaluate another index
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # import rag/ from project root

from rag.chroma_store import load_store
from rag.generate import build_messages, generate
from rag.load import load_documents
from rag.retrieve import MODES, Retriever

MAX_K = 10                       # retrieval is scored down to rank 10
IDK = "don't know"


def norm(s: str) -> str:
    """Lowercase, drop commas/curly quotes ('$1500' matches '1,500'), and collapse
    whitespace so text broken across lines (hard-wrapped PDFs) still matches."""
    return " ".join(s.lower().replace(",", "").replace("’", "'").split())


def retrieval_rank(results, evidence: list[str]) -> int | None:
    """Rank at which ALL evidence snippets have appeared (None = not in top MAX_K)."""
    worst = 0
    for snippet in evidence:
        # embed_text = heading + text: exactly what was embedded and what the LLM sees
        rank = next((r for r, (_, c) in enumerate(results, 1)
                     if norm(snippet) in norm(c.embed_text)), None)
        if rank is None:
            return None
        worst = max(worst, rank)
    return worst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index")
    p.add_argument("--k", type=int, default=5, help="chunks given to the LLM")
    p.add_argument("--questions", default="eval/questions.json")
    p.add_argument("--mode", choices=MODES, default="hybrid", help="retrieval mode")
    p.add_argument("--rerank", action="store_true", help="LLM re-ranking of the top 10")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true", help="print answers that failed")
    args = p.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    store = load_store(args.index)
    retriever = Retriever(store)

    # Sanity check: every evidence snippet must exist in the docs, or the test is broken.
    all_text = norm(" ".join(d.text for d in load_documents(store.config.get("docs", "data/docs"))))
    for q in questions:
        for e in q["evidence"]:
            if norm(e) not in all_text:
                sys.exit(f"Broken test '{q['id']}': evidence {e!r} not found in docs")

    cfg = store.config
    print(f"Index: {args.index}  ({cfg.get('strategy')}, size={cfg.get('size')}, "
          f"overlap={cfg.get('overlap')}, {len(store.chunks)} chunks)   "
          f"mode={args.mode}{' +rerank' if args.rerank else ''}   LLM k={args.k}\n")
    print(f"{'id':<19} {'type':<13} {'ret. rank':>9}  {'answer':<6}  diagnosis")
    print("-" * 70)

    rows = []
    for q in questions:
        results = retriever.search(q["question"], k=MAX_K, mode=args.mode, rerank=args.rerank)
        answerable = bool(q["evidence"])
        rank = retrieval_rank(results, q["evidence"]) if answerable else None

        answer, correct, diagnosis = "", None, ""
        if not args.retrieval_only:
            answer = generate(build_messages(q["question"], results[:args.k]))
            said_idk = IDK in norm(answer)
            if answerable:
                correct = all(norm(m) in norm(answer) for m in q["must_include"])
                stale = [v for v in q.get("stale_values", []) if norm(v) in norm(answer)]
                if correct:
                    diagnosis = "ok"
                elif stale:
                    diagnosis = "stale-answer"         # quoted an outdated document
                elif rank is None or rank > args.k:
                    diagnosis = "retrieval-miss"       # answer never reached the LLM
                elif said_idk:
                    diagnosis = "false-refusal"        # had it, said "don't know"
                else:
                    diagnosis = "generation-miss"      # had it, answered wrong
            else:
                correct = said_idk
                diagnosis = "ok" if correct else "hallucination"

        rank_s = "—" if not answerable else (str(rank) if rank else f">{MAX_K}")
        ans_s = "" if correct is None else ("PASS" if correct else "FAIL")
        print(f"{q['id']:<19} {q['type']:<13} {rank_s:>9}  {ans_s:<6}  {diagnosis}")
        if args.verbose and correct is False:
            print(f"    Q: {q['question']}\n    expected: {q['must_include'] or IDK}\n"
                  f"    got: {answer[:300]}\n")
        rows.append({**q, "rank": rank, "correct": correct, "diagnosis": diagnosis})

    # ---------------- summary ----------------
    scored = [r for r in rows if r["evidence"]]
    print("\nRETRIEVAL  (answerable questions: %d)" % len(scored))
    for k in (1, 3, 5, 10):
        hits = sum(1 for r in scored if r["rank"] and r["rank"] <= k)
        print(f"  recall@{k:<3} {hits:>2}/{len(scored)}  {100 * hits / len(scored):5.1f}%")
    mrr = sum(1 / r["rank"] for r in scored if r["rank"]) / len(scored)
    print(f"  MRR        {mrr:.3f}   (1.0 = answer always ranked first)")

    if args.retrieval_only:
        return
    ok = sum(1 for r in rows if r["correct"])
    print(f"\nANSWERS    {ok}/{len(rows)} correct  ({100 * ok / len(rows):.1f}%)")

    by_type = defaultdict(lambda: [0, 0])
    for r in rows:
        by_type[r["type"]][0] += bool(r["correct"])
        by_type[r["type"]][1] += 1
    for t, (good, total) in sorted(by_type.items()):
        print(f"  {t:<13} {good}/{total}")

    fails = defaultdict(list)
    for r in rows:
        if not r["correct"]:
            fails[r["diagnosis"]].append(r["id"])
    if fails:
        print("\nFAILURES BY CAUSE")
        for d, ids in fails.items():
            print(f"  {d:<16} {', '.join(ids)}")


if __name__ == "__main__":
    main()
