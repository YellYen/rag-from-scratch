"""Stage 3 playground: do similar meanings really land close together?

Examples:
    python explore_embeddings.py                    # run the built-in experiments
    python explore_embeddings.py "sentence A" "sentence B" ["sentence C" ...]
                                                    # compare your own sentences
"""
import sys

from rag.embed import cosine, embed


def bar(score: float) -> str:
    """Little text bar so the scores are easy to compare at a glance."""
    return "█" * max(0, round(score * 30))


def compare_pairs(title: str, pairs: list[tuple[str, str]]):
    print(f"\n=== {title} ===")
    flat = [t for pair in pairs for t in pair]
    vecs = embed(flat)
    for i, (a, b) in enumerate(pairs):
        s = cosine(vecs[2 * i], vecs[2 * i + 1])
        print(f"{s:.3f} {bar(s):<30} {a!r}  vs  {b!r}")


def rank_against_query(query: str, candidates: list[str]):
    print(f"\n=== Which text best matches the QUESTION? ===")
    print(f"Q: {query!r}\n")
    q = embed([query], kind="query")[0]
    docs = embed(candidates, kind="document")
    scored = sorted(((cosine(q, d), c) for d, c in zip(docs, candidates)), reverse=True)
    for rank, (s, c) in enumerate(scored, 1):
        print(f"{rank}. {s:.3f} {bar(s):<30} {c}")


if __name__ == "__main__":
    if len(sys.argv) > 2:                       # user-supplied sentences
        texts = sys.argv[1:]
        vecs = embed(texts)
        print("Pairwise cosine similarity:\n")
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                s = cosine(vecs[i], vecs[j])
                print(f"{s:.3f} {bar(s):<30} {texts[i]!r}  vs  {texts[j]!r}")
        sys.exit()

    v = embed(["Hello"])[0]
    print(f"One text -> {v.shape[0]} numbers. Length (norm) = {sum(v * v) ** 0.5:.3f}")

    compare_pairs("Same meaning, DIFFERENT words (should score high)", [
        ("How do I reset my password?", "Steps to recover my account login"),
        ("How many vacation days do I get?", "What is my annual PTO allowance?"),
        ("The tent weighs 1.6 kg", "This shelter is very light to carry"),
    ])

    compare_pairs("Unrelated topics (should score low)", [
        ("How do I reset my password?", "The tent weighs 1.6 kg"),
        ("What is my annual PTO allowance?", "Return shipping costs $7.95"),
    ])

    compare_pairs("SAME words, different meaning (tricky!)", [
        ("I sat on the river bank", "I deposited money at the bank"),
        ("The dog bit the man", "The man bit the dog"),
    ])

    compare_pairs("Near-identical facts, different numbers (embeddings struggle)", [
        ("Employees get 18 days of PTO per year", "Employees get 26 days of PTO per year"),
        ("Call extension 4357 for security", "Call extension 9120 for security"),
    ])

    rank_against_query("How much can I spend on a hotel in London?", [
        "In high-cost cities (New York, San Francisco, London, Tokyo, and Zurich) the cap is $325 per night.",
        "The nightly hotel cap is $220 in standard cities.",
        "The daily meal allowance while traveling is $75 per day within the United States.",
        "Northwind's Vancouver office runs Canadian operations.",
        "Customers may return unused items within 60 days of purchase.",
    ])
