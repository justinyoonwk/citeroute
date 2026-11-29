"""FastAPI service: search API + agent API, with Prometheus metrics and a failed-request log.

Run:  .venv/Scripts/uvicorn citeroute.serve.app:app --host 0.0.0.0 --port 8090 --workers 1
Endpoints
  GET  /search?q=...&method=hybrid_linear&k=10&sources=arxiv   (no LLM; used by the load test)
  POST /answer {"question": ..., "config": "hybrid__haiku__on"}  (agent; paid LLM calls)
  GET  /metrics                                                  (Prometheus)
  GET  /healthz
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel

from ..search.client import Searcher

ROOT = Path(__file__).resolve().parents[3]
FAIL_LOG = ROOT / "logs" / "failed_requests.jsonl"
CFG = json.loads((ROOT / "config/retrieval.json").read_text())

REQS = Counter("citeroute_requests_total", "requests", ["endpoint", "status"])
LAT = Histogram("citeroute_request_seconds", "end-to-end latency", ["endpoint", "method"],
                buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 30, 60))
STAGE = Histogram("citeroute_stage_seconds", "latency per pipeline stage", ["stage"],
                  buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 30))
COST = Counter("citeroute_api_cost_usd_total", "estimated API cost", ["stage", "model"])
TOKENS = Counter("citeroute_llm_tokens_total", "LLM tokens", ["model", "direction"])
VERDICT = Counter("citeroute_verifier_verdicts_total", "verifier sentence verdicts", ["verdict"])
CONFIG_USED = Counter("citeroute_config_used_total", "pipeline configs served", ["config"])

app = FastAPI(title="CiteRoute")
searcher = Searcher(reranker_name=CFG["reranker"], rerank_n=CFG["rerank_n"], rerank_base=CFG["rerank_base"],
                    extra={"input.query(wl)": CFG["hybrid_wl"]})
_fail_lock = threading.Lock()


def log_failure(endpoint: str, payload: dict, err: Exception):
    FAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _fail_lock, open(FAIL_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "endpoint": endpoint, "payload": payload,
                            "error": f"{type(err).__name__}: {err}"[:500],
                            "trace": traceback.format_exc()[-1500:]}) + "\n")


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/search")
def search(q: str = Query(..., min_length=1), method: str = "hybrid_linear", k: int = 10, sources: str = "arxiv"):
    t0 = time.perf_counter()
    try:
        hits, t = searcher.search(q, method, k=k, sources=sources.split(","))
    except Exception as e:
        REQS.labels("search", "error").inc()
        log_failure("search", {"q": q, "method": method, "k": k, "sources": sources}, e)
        raise HTTPException(500, str(e)[:200])
    for st_name in ("embed", "vespa", "rerank"):
        if t[f"{st_name}_ms"] > 0:
            STAGE.labels(st_name).observe(t[f"{st_name}_ms"] / 1000)
    LAT.labels("search", method).observe(time.perf_counter() - t0)
    REQS.labels("search", "ok").inc()
    return {"timing_ms": {k_: round(v, 2) for k_, v in t.items()},
            "hits": [{"id": h.id, "title": h.title, "year": h.year, "score": h.score} for h in hits]}


class AnswerReq(BaseModel):
    question: str
    config: str | None = None  # e.g. "hybrid__haiku__on"; None -> router decides


_agent_state = {}


def _agent_parts():
    """Lazy: NLI + verifier + router are loaded on first /answer call."""
    if not _agent_state:
        from ..verify.citations import CitationChecker
        from ..verify.verifier import CascadeVerifier, LLMVerifier, NLIVerifier
        tun = json.loads((ROOT / "results/verifier/tuning_train.json").read_text())
        nli = NLIVerifier(t_sup=tun["nli_threshold"], t_part=tun["nli_threshold"] / 3)
        b = tun["cascade_band"]
        _agent_state["checker"] = CitationChecker(CascadeVerifier(nli, LLMVerifier("gemini-2.5-flash-lite", tag="serve.verify"),
                                                                  b["lo"], b["hi"]))
        router_path = ROOT / "results/router/router.pkl"
        if router_path.exists():
            import pickle
            _agent_state["router"] = pickle.loads(router_path.read_bytes())
    return _agent_state


@app.post("/answer")
def answer(req: AnswerReq, request: Request):
    from .. import llm
    from ..agent.agent import ResearchAgent
    from ..agent.verified import run_verified
    LLMS = {"local": "local/qwen2.5-7b", "haiku": "claude-haiku-5-5", "flash": "gemini-2.5-flash", "sonnet": "claude-sonnet-5-5"}
    RETR = {"bm25": "bm25", "hybrid": "hybrid_linear", "rerank": "hybrid_rerank"}
    t0 = time.perf_counter()
    try:
        parts = _agent_parts()
        cfg = req.config
        if cfg is None:
            cfg = parts["router"].choose(req.question) if "router" in parts else "hybrid__haiku__off"
        rn, ln, vf = cfg.split("__")
        CONFIG_USED.labels(cfg).inc()
        agent = ResearchAgent(searcher, LLMS[ln], RETR[rn], tag="serve.agent")
        res = agent.run(req.question)
        info = None
        if vf == "on":
            res, info = run_verified(agent, parts["checker"], req.question, "research", base=res)
            for v in info.get("verdicts_before", []):
                VERDICT.labels(v).inc()
            COST.labels("verifier", "gemini-2.5-flash-lite").inc(info.get("verifier_cost_est", 0.0))
        for c in res.calls:
            COST.labels("generate", c["model"]).inc(llm.price(c["model"], c["in"], c["out"]))
            TOKENS.labels(c["model"], "in").inc(c["in"])
            TOKENS.labels(c["model"], "out").inc(c["out"])
        if res.error:
            raise RuntimeError(res.error)
    except Exception as e:
        REQS.labels("answer", "error").inc()
        log_failure("answer", req.model_dump(), e)
        raise HTTPException(500, str(e)[:200])
    LAT.labels("answer", cfg).observe(time.perf_counter() - t0)
    REQS.labels("answer", "ok").inc()
    return {"config": cfg, "answer": res.answer, "citations": [p for p in res.passages if p["id"] in res.cited_ids],
            "verifier": info, "cost_usd": sum(llm.price(c["model"], c["in"], c["out"]) for c in res.calls)}
