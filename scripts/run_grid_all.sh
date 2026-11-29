#!/usr/bin/env bash
# Phase 4 full grid: 3 retrieval x {haiku, flash, local} x verifier on/off, plus sonnet on rerank (premium tier).
# API models run first with vLLM stopped: on this Windows/WSL2 host the vLLM GPU reservation also consumes
# system commit (pagefile grew to 32 GB and the disk filled). vLLM is started only for the local stage.
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1 LLM_CONCURRENCY=16
PY=.venv/Scripts/python
$PY scripts/run_grid.py --llms haiku flash --retrievals bm25 hybrid rerank --split all --workers 12
$PY scripts/run_grid.py --llms sonnet --retrievals rerank --split all --workers 12
echo API_STAGE_DONE
docker start vllm
for i in $(seq 1 120); do curl -s 127.0.0.1:8000/v1/models | grep -q qwen && break; sleep 5; done
$PY scripts/run_grid.py --llms local --retrievals bm25 hybrid rerank --split all --workers 12
echo GRID_DONE
