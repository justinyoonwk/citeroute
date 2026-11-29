#!/usr/bin/env bash
# Phase 1 final: test-split evaluation of every rank profile with the dev-chosen settings (config/retrieval.json).
# Run on an idle machine (no vLLM, no feeding) so latency is comparable. Output: results/retrieval/<bench>_test.json
set -eu
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
RR=$($PY -c "import json;print(json.load(open('config/retrieval.json'))['reranker'])")
N=$($PY -c "import json;print(json.load(open('config/retrieval.json'))['rerank_n'])")
BASE=$($PY -c "import json;print(json.load(open('config/retrieval.json'))['rerank_base'])")
WL=$($PY -c "import json;print(json.load(open('config/retrieval.json'))['hybrid_wl'])")
for b in litsearch scifact scidocs; do
  $PY scripts/eval_retrieval.py --bench $b --split test --methods bm25 dense hybrid_rrf --reranker $RR --rerank-n $N --rerank-base $BASE
  $PY scripts/eval_retrieval.py --bench $b --split test --methods hybrid_linear hybrid_rerank --reranker $RR --rerank-n $N \
      --rerank-base $BASE --extra "{\"input.query(wl)\": $WL}"
done
echo FINAL_DONE
