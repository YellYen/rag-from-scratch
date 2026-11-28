#!/usr/bin/env bash
# Stage 7f: the messy-docs experiment, end to end.
# Builds one index per configuration, runs the full eval on each, and prints
# a summary. Takes ~15 minutes (contextual labels alone are ~5).
#
#   bash messy_experiment.sh            # rebuild everything and evaluate
#   SKIP_BUILD=1 bash messy_experiment.sh   # just re-run the evals
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
mkdir -p eval/results

if [ -z "$SKIP_BUILD" ]; then
  $PY make_messy.py
  $PY index.py --out index                                                     # clean baseline
  $PY index.py --docs data/messy_docs --out index_messy                        # messy, no fixes
  $PY index.py --docs data/messy_docs --out index_m_clean   --clean
  $PY index.py --docs data/messy_docs --out index_m_dedup   --clean --dedup
  $PY index.py --docs data/messy_docs --out index_m_semantic --clean --dedup --strategy semantic
  $PY index.py --docs data/messy_docs --out index_m_context --clean --dedup --context
fi

run() {  # name, index, extra args
  echo "=== $1"
  $PY eval/run_eval.py --index "$2" "${@:3}" > "eval/results/$1.txt"
  grep -E "recall@1 |recall@5 |MRR|ANSWERS" "eval/results/$1.txt"
  sed -n '/FAILURES BY CAUSE/,$p' "eval/results/$1.txt"
}

run 1_clean_docs        index
run 2_messy_raw         index_messy
run 3_messy_clean       index_m_clean
run 4_messy_clean_dedup index_m_dedup
run 5_messy_semantic    index_m_semantic
run 6_messy_context     index_m_context
run 7_messy_dedup_rerank index_m_dedup --rerank
