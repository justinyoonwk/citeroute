#!/usr/bin/env bash
# Phase 1 dev tuning, round 2: reranker bge-reranker-v2-m3 on top of hybrid_linear (wl=0.3), top-N in {20,50,100}.
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python"
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
for b in litsearch scifact; do
  L=""; [ "$b" = scifact ] && L="--limit 400"
  for n in 20 50 100; do
    $PY scripts/eval_retrieval.py --bench $b --split dev $L --methods hybrid_rerank --reranker BAAI/bge-reranker-v2-m3 \
      --rerank-base hybrid_linear --rerank-n $n --tag _tune2_lin_n$n
  done
done
echo TUNE2_DONE
