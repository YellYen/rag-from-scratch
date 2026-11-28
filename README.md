# RAG from Scratch

A Retrieval-Augmented Generation (RAG) system built step by step in plain Python, running fully locally with [Ollama](https://ollama.com). It answers questions about a fictional company handbook, with citations.

I built it to understand how RAG works underneath rather than to wrap a framework. Each component is a small, readable module (about 1,400 lines in total), and every upgrade was measured with an evaluation set instead of judged by eye.

```
$ python ask.py "How much can I spend per night on a hotel in London?"

According to [1], the hotel cap per night in high-cost cities, including London, is $325 per night.

Sources:
  [1] 02_expenses.md › Hotels
  [2] 02_expenses.md › Meals
  ...
```

## What's inside

| Area | Implementation |
|---|---|
| Chunking | Heading-aware recursive splitter with overlap, plus fixed-size and semantic (embedding-based) strategies |
| Embeddings | `nomic-embed-text` via Ollama, with the model's query/document task prefixes |
| Vector store | A NumPy brute-force store, plus a [Chroma](https://www.trychroma.com) (HNSW) backend behind the same interface, both with metadata filters |
| Retrieval | Vector search, BM25 keyword search (written from scratch), and hybrid search merged with Reciprocal Rank Fusion |
| Re-ranking | LLM-as-judge re-ranking of the top 10 candidates |
| Generation | `llama3.2` (3B) with a grounding prompt: answer only from context, cite `[n]`, say "I don't know" otherwise |
| Evaluation | 21-question test set that scores retrieval (recall@k, MRR) and answers separately and labels each failure by cause |
| Messy data | Boilerplate removal, line unwrapping, heading recovery, date-based deduplication of stale versions, and LLM-written contextual chunk labels |

## How it works

```
INDEXING (python index.py)
  documents → load → [clean] → chunk → [LLM context labels] → embed → [dedup] → save index/

QUERYING (python ask.py "...")
  question → vector search ─┐
           → BM25 search  ──┴─► Reciprocal Rank Fusion → [re-rank] → top 5 chunks
           → prompt (rules + numbered chunks + question) → llama3.2 → answer + citations
```

Steps in `[brackets]` are optional flags.

## Results

All numbers come from `eval/run_eval.py` on the 21-question test set (18 answerable questions plus 3 deliberately unanswerable ones).

### Baseline: no RAG vs RAG
Without retrieval, llama3.2 got **0 of 4** handbook questions right. It refused three times and, for the fourth, invented a manufacturer ("Coleman") for a fictional tent. With RAG it answered all four correctly, with citations.

### Retrieval methods (clean documents)

| Mode | recall@1 | recall@3 | MRR | Answers |
|---|---|---|---|---|
| Vector only | **88.9%** | 94.4% | 0.924 | 20/21 |
| BM25 only | 66.7% | 88.9% | 0.797 | — |
| Hybrid (RRF) | 83.3% | **100%** | 0.917 | 21/21 |
| Hybrid + re-rank | **88.9%** | **100%** | **0.944** | 21/21 |

- **Vector search** handles paraphrases ("money off company gear" finds the "40% discount" section) but misses exact codes: it ranked the wrong tent first for SKU `NW-TNT-0215`.
- **BM25** finds the exact code immediately but fails on synonyms.
- **Hybrid** gets the strengths of both. It is the only mode with every answer in the top 3.
- **Re-ranking** recovers the paraphrase cases hybrid pushed to #2. It costs about 5 s per question with a local 3B judge.

### Messy-documents experiment
I generated a realistically messy copy of the corpus: everything merged into one file, headings stripped, lines hard-wrapped, repeated page headers and footers, and an **outdated 2023 duplicate of the policies with conflicting numbers**. Then I measured each fix in isolation (an ablation):

| Configuration | recall@1 | MRR | Answers |
|---|---|---|---|
| Clean documents (reference) | 83.3% | 0.917 | 21/21 |
| Messy, no fixes | 72.2% | 0.852 | 18/21 |
| + cleanup | 55.6% | 0.769 | 18/21 |
| + cleanup + dedup | 77.8% | 0.889 | **21/21** |
| + cleanup + dedup, semantic chunking | 66.7% | 0.806 | 17/21 |
| + cleanup + dedup + LLM context labels | 83.3% | 0.897 | 19/21 |
| + cleanup + dedup + re-rank | **88.9%** | **0.944** | **21/21** |

## What I learned

1. **The outdated duplicate did more damage than all the formatting problems.** Two of three failures came from the system quoting the stale 2023 file. Keeping sources versioned matters more than clean formatting.
2. **Fixes interact.** Cleanup *on its own* made retrieval worse. It tidied the old file too, so the stale chunks gained neat headings and outranked the current ones. Cleanup plus dedup restored 21/21. Testing fixes one at a time and in combination caught this.
3. **Embeddings capture topic, not detail.** "18 days of PTO" vs "26 days of PTO" scores 0.997 similarity, and "the dog bit the man" vs "the man bit the dog" scores 0.990. That's why retrieval passes the top 5 to the LLM rather than the top 1, and why hybrid search and re-ranking help. The same weakness turned into a useful tool: deduplication detects old and new versions of a paragraph *because* their embeddings barely differ.
4. **RAG fails in two places, and you have to measure them separately.** For "4th-year PTO" the right chunk was ranked #1 and the 3B model still answered 26 instead of 22. Better retrieval can't fix that. A stronger model can.
5. **Check surprising results by hand, good ones included.** The eval itself had a bug (it ignored text in headings). And a "fix" that took answers to 21/21 turned out to be luck: unrelated context changes had flipped the small model's reading.
6. **Simple beats clever on this data.** Semantic chunking and LLM context labels underperformed rule-based cleanup with dedup. The best combination was cleanup + dedup + hybrid search + re-ranking.

## Running it

Requirements: Python 3.10+ and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2
ollama pull nomic-embed-text

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python check_setup.py          # confirm both models respond
python index.py                # build the index
python ask.py                  # interactive Q&A
```

Useful commands:

```bash
python ask.py "question" --show-chunks --show-prompt   # see what the LLM saw
python ask.py "question" --no-rag                      # the LLM alone, for comparison
python search.py "question" --compare                  # vector vs BM25 vs hybrid
python eval/run_eval.py -v                             # full evaluation
python eval/run_eval.py --mode vector --rerank         # evaluate other settings
bash messy_experiment.sh                               # rerun the messy-docs ablation (~15 min)
```

## Project structure

```
rag/
  load.py           read files into Documents
  chunk.py          heading-aware / fixed / semantic chunking
  embed.py          Ollama embeddings
  store.py          NumPy vector store
  chroma_store.py   Chroma backend + load_store() auto-detect
  bm25.py           BM25 keyword search
  retrieve.py       vector / bm25 / hybrid (RRF) retriever
  rerank.py         LLM re-ranker
  generate.py       grounding prompt + LLM call
  clean.py          boilerplate removal, unwrapping, heading recovery
  dedup.py          drop chunks superseded by newer documents
  contextualize.py  LLM-written contextual chunk labels
index.py            build an index
ask.py              ask questions (the full RAG pipeline)
search.py           retrieval only, no LLM
eval/               test questions + evaluation script
data/docs/          the fictional "Northwind Outdoors" handbook (8 files)
make_messy.py       generate data/messy_docs/
explore_*.py        playgrounds for chunking and embeddings
no_rag_demo.py      the LLM without retrieval
```

The handbook company, "Northwind Outdoors," is fictional on purpose, so the LLM can't answer from its training data and every correct answer has to come from retrieval.

## Possible next steps

- Query rewriting for follow-up questions in a conversation (multi-query and HyDE)
- Text-to-SQL over a product spreadsheet, with a router choosing between SQL and RAG
- A purpose-built cross-encoder re-ranker in place of the LLM judge
- A larger generation model, to address the remaining reasoning errors
- A small chat UI
