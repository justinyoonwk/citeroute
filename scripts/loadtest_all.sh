#!/usr/bin/env bash
# Phase 5 load test (no LLM calls). Run with vLLM and the grid stopped.
# 1) engine level: vespa-fbench inside the Vespa container, BM25 queries, closed loop with N clients
# 2) API level: open-loop QPS steps against FastAPI /search for bm25 / hybrid_linear / hybrid_rerank
set -u
cd "$(dirname "$0")/.."
mkdir -p results/loadtest
for c in 1 4 16 32 64; do
  MSYS_NO_PATHCONV=1 docker exec vespa /opt/vespa/bin/vespa-fbench -n $c -s 30 -c 0 -q /work/vespa/fbench_bm25.txt localhost 8080 \
    > results/loadtest/fbench_bm25_c$c.txt 2>&1
  echo "fbench clients=$c done"
done
export PYTHONUTF8=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
.venv/Scripts/uvicorn citeroute.serve.app:app --host 0.0.0.0 --port 8090 --workers 1 > logs/api_loadtest.log 2>&1 &
API_PID=$!
until curl -s 127.0.0.1:8090/healthz | grep -q ok; do sleep 2; done
.venv/Scripts/python scripts/loadtest.py --methods bm25 --qps 5 10 20 40 80 160 --duration 30 --note "single uvicorn worker"
.venv/Scripts/python scripts/loadtest.py --methods hybrid_linear --qps 5 10 20 40 80 --duration 30 --note "single uvicorn worker"
.venv/Scripts/python scripts/loadtest.py --methods hybrid_rerank --qps 2 4 8 12 16 --duration 30 --note "single uvicorn worker"
kill $API_PID
echo LOADTEST_DONE
