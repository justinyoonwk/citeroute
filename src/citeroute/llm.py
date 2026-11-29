"""Single entry point for every LLM call in the project.

Responsibilities: provider routing (Letsur Responses API, local vLLM, OpenRouter backup),
retry with backoff, timeout, a simple concurrency limit, an on-disk response cache, and
per-call token / cost logging to logs/cost.jsonl with a hard budget guard.

Secrets are read from .env and are never logged or printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

COST_LOG = ROOT / "logs" / "cost.jsonl"
CACHE_DB = ROOT / "cache" / "llm.sqlite"
BUDGET_USD = 30.0
STOP_AT_USD = 27.0  # 90% of budget: stop and ask the user
LOCAL_URL = os.environ.get("LOCAL_LLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
LOCAL_PREFIX = "local/"  # model names like "local/qwen2.5-7b"
OPENROUTER_PREFIX = "openrouter/"

_PRICES = json.loads((ROOT / "config" / "prices_letsur.json").read_text())["models"]
_lock = threading.Lock()
_sem = threading.BoundedSemaphore(int(os.environ.get("LLM_CONCURRENCY", "8")))
_local_inflight = {"n": 0}  # concurrent local (vLLM) requests, for GPU-time attribution


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cached: bool
    raw_usage: dict = field(default_factory=dict)


# ---------------------------------------------------------------- cost accounting
def spent_usd() -> float:
    if not COST_LOG.exists():
        return 0.0
    tot = 0.0
    with open(COST_LOG, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not r.get("cached"):
                tot += r.get("cost_usd", 0.0)
    return tot


_spent_cache = {"v": None}


def _spent() -> float:
    if _spent_cache["v"] is None:
        _spent_cache["v"] = spent_usd()
    return _spent_cache["v"]


def price(model: str, tin: int, tout: int) -> float:
    if model.startswith(LOCAL_PREFIX):
        return 0.0
    m = model.removeprefix(OPENROUTER_PREFIX)
    p = _PRICES.get(m)
    if p is None:
        raise KeyError(f"no price for model {model}")
    return tin * p["input"] + tout * p["output"]


def _log(rec: dict) -> None:
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        with open(COST_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if not rec.get("cached"):
            _spent_cache["v"] = _spent() + rec.get("cost_usd", 0.0)


# ---------------------------------------------------------------- cache
_local = threading.local()


def _db() -> sqlite3.Connection:
    if getattr(_local, "db", None) is None:
        CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(CACHE_DB, timeout=60)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        _local.db = db
    return _local.db


def _cache_get(k: str):
    row = _db().execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
    return json.loads(row[0]) if row else None


def _cache_put(k: str, v: dict) -> None:
    db = _db()
    db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, json.dumps(v)))
    db.commit()


# ---------------------------------------------------------------- providers
def _letsur(model, system, user, max_tokens, temperature, reasoning, timeout):
    url = os.environ["LETSUR_GATEWAY_URL"]
    hdr = {"Authorization": f"Bearer {os.environ['AI_GATEWAY_TOKEN']}", "Content-Type": "application/json"}
    body = {"model": model, "input": user, "max_output_tokens": max_tokens}
    if system:
        body["instructions"] = system
    if temperature is not None:
        body["temperature"] = temperature
    if reasoning:
        body["reasoning"] = {"effort": reasoning}
    r = requests.post(url, headers=hdr, json=body, timeout=timeout)
    if r.status_code != 200:
        raise _HTTPError(r.status_code, r.text[:300])
    d = r.json()
    text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                   for c in o.get("content", []) if c.get("type") == "output_text")
    u = dict(d.get("usage") or {})
    if d.get("status") == "incomplete":
        u["incomplete"] = (d.get("incomplete_details") or {}).get("reason", "unknown")
    return text, u.get("input_tokens", 0), u.get("output_tokens", 0), u


def _chat(url, key, model, system, user, max_tokens, temperature, timeout):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens}
    if temperature is not None:
        body["temperature"] = temperature
    hdr = {"Content-Type": "application/json"}
    if key:
        hdr["Authorization"] = f"Bearer {key}"
    r = requests.post(url, headers=hdr, json=body, timeout=timeout)
    if r.status_code != 200:
        raise _HTTPError(r.status_code, r.text[:300])
    d = r.json()
    u = d.get("usage") or {}
    return d["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0), u


class _HTTPError(RuntimeError):
    def __init__(self, code, msg):
        super().__init__(f"HTTP {code}: {msg}")
        self.code = code


# ---------------------------------------------------------------- public API
def call(model: str, user: str, system: str | None = None, *, max_tokens: int = 1024,
         temperature: float | None = 0.0, reasoning: str | None = None, tag: str = "misc",
         use_cache: bool = True, timeout: float = 120.0, retries: int = 5) -> LLMResult:
    """Call a model. `model` is a Letsur id, 'local/<name>' (vLLM) or 'openrouter/<id>'.

    temperature=None omits the parameter (needed for reasoning models that reject it).
    `tag` is a free-form label (e.g. 'p2.agent') used to split costs by phase.
    """
    key_src = json.dumps([model, system, user, max_tokens, temperature, reasoning], sort_keys=True)
    k = hashlib.sha256(key_src.encode()).hexdigest()
    if use_cache:
        hit = _cache_get(k)
        if hit is not None:
            _log({"ts": time.time(), "model": model, "tag": tag, "input_tokens": hit["in"],
                  "output_tokens": hit["out"], "cost_usd": 0.0, "cached": True, "latency_s": 0.0})
            return LLMResult(hit["text"], model, hit["in"], hit["out"], 0.0, 0.0, True, hit.get("usage", {}))

    if not model.startswith(LOCAL_PREFIX) and _spent() >= STOP_AT_USD:
        raise BudgetExceeded(f"spent ${_spent():.2f} >= stop threshold ${STOP_AT_USD}")

    last = None
    for attempt in range(retries):
        t0 = time.time()
        try:
            with _sem:
                if model.startswith(LOCAL_PREFIX):
                    with _lock:
                        _local_inflight["n"] += 1
                        n_start = _local_inflight["n"]
                    try:
                        text, tin, tout, u = _chat(LOCAL_URL, None, model.removeprefix(LOCAL_PREFIX), system, user,
                                                   max_tokens, temperature, timeout)
                    finally:
                        with _lock:
                            n_end = _local_inflight["n"]
                            _local_inflight["n"] -= 1
                    # GPU time attributed to this request = latency / average number of requests sharing the GPU
                    u = dict(u, gpu_s=(time.time() - t0) / max(1.0, (n_start + n_end) / 2))
                elif model.startswith(OPENROUTER_PREFIX):
                    text, tin, tout, u = _chat("https://openrouter.ai/api/v1/chat/completions",
                                               os.environ["OPENROUTER_API_KEY"], model.removeprefix(OPENROUTER_PREFIX),
                                               system, user, max_tokens, temperature, timeout)
                else:
                    text, tin, tout, u = _letsur(model, system, user, max_tokens, temperature, reasoning, timeout)
            break
        except _HTTPError as e:
            last = e
            if e.code in (400, 401, 403, 404):
                raise
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
        time.sleep(min(60, 2 ** attempt + 0.5))
    else:
        raise RuntimeError(f"{model}: failed after {retries} attempts: {last}")

    dt = time.time() - t0
    cost = price(model, tin, tout)
    if u.get("incomplete") and not text.strip() and max_tokens < 4096:
        # all output budget went to (possibly hidden) reasoning: log the spent call, retry once with a larger budget
        _log({"ts": time.time(), "model": model, "tag": tag, "input_tokens": tin, "output_tokens": tout,
              "cost_usd": cost, "cached": False, "latency_s": round(dt, 3), "incomplete": u["incomplete"]})
        return call(model, user, system, max_tokens=min(4096, int(max_tokens * 2.5)), temperature=temperature,
                    reasoning=reasoning, tag=tag, use_cache=use_cache, timeout=timeout, retries=retries)
    _log({"ts": time.time(), "model": model, "tag": tag, "input_tokens": tin, "output_tokens": tout,
          "cost_usd": cost, "cached": False, "latency_s": round(dt, 3), "gpu_s": round(u.get("gpu_s", 0.0), 3)})
    if use_cache:
        _cache_put(k, {"text": text, "in": tin, "out": tout, "usage": u})
    return LLMResult(text, model, tin, tout, cost, dt, False, u)


def parse_json(text: str):
    """Extract the first JSON object/array from a model response."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i, j = s.find(open_c), s.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(s[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in response: {text[:200]!r}")
