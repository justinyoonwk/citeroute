#!/usr/bin/env bash
# Bring up the full local stack.
#   docker compose: Vespa (+ optional vLLM, Elasticsearch, Prometheus, Grafana)
#   host process  : FastAPI search/agent API on :8090 (GPU models: embedder, reranker, NLI)
# The API runs on the host, not in compose: a CUDA+torch image would need ~10 GB more disk than this machine had.
set -eu
cd "$(dirname "$0")/.."
PROFILES="--profile monitoring"
[ "${WITH_LLM:-0}" = 1 ] && PROFILES="$PROFILES --profile llm"
HF_HOME_HOST=${HF_HOME_HOST:-$HOME/.cache/huggingface} docker compose $PROFILES up -d
until curl -s 127.0.0.1:8080/state/v1/health | grep -q '"up"'; do sleep 2; done
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
exec .venv/Scripts/uvicorn citeroute.serve.app:app --host 0.0.0.0 --port 8090 --workers 1
