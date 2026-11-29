#!/usr/bin/env bash
# Phase 4 full grid: 3 retrieval x {local, haiku, flash} x verifier on/off, plus sonnet on rerank (premium tier).
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 LLM_CONCURRENCY=16
PY=.venv/Scripts/python
$PY scripts/run_grid.py --llms haiku local flash --retrievals bm25 hybrid rerank --split all --workers 12
$PY scripts/run_grid.py --llms sonnet --retrievals rerank --split all --workers 12
echo GRID_DONE
