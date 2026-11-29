#!/usr/bin/env bash
# Phase 1 dev-only tuning. Results: results/retrieval/<bench>_dev_tune*.json. Latency here is NOT reported
# (other GPU jobs and feeding run concurrently); final latency comes from the test run on an idle machine.
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
for b in litsearch scifact; do
  L=""; [ "$b" = scifact ] && L="--limit 400"
  $PY scripts/eval_retrieval.py --bench $b --split dev $L --methods bm25 bm25_title2 dense hybrid_rrf --tag _tune
  for wl in 0.1 0.2 0.3 0.5 0.7; do
    $PY scripts/eval_retrieval.py --bench $b --split dev $L --methods hybrid_linear --extra "{\"input.query(wl)\": $wl}" --tag _tune_wl$wl
  done
  for rr in BAAI/bge-reranker-base cross-encoder/ms-marco-MiniLM-L-6-v2 BAAI/bge-reranker-v2-m3; do
    n=$(basename $rr)
    $PY scripts/eval_retrieval.py --bench $b --split dev $L --methods hybrid_rerank --reranker $rr --rerank-n 50 --tag _tune_$n
  done
done
echo TUNE_DONE
