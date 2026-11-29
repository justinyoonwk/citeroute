"""Vespa query client with the rank profiles used throughout the project.

Methods (the `method` argument):
  bm25            lexical only (weakAnd over title+abstract), rank-profile bm25
  dense           nearestNeighbor over bge-small embeddings (HNSW), rank-profile dense
  hybrid_linear   (userQuery OR nearestNeighbor), global-phase normalized linear fusion
  hybrid_rrf      same retrieval, global-phase reciprocal rank fusion
  hybrid_rerank   hybrid_rrf top-N, then an external cross-encoder rescoring top-N

Every call returns (hits, timings) where timings splits latency into embed / vespa / rerank (ms).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import requests

from .embed import embed_queries

VESPA = "http://127.0.0.1:8080/search/"  # not localhost: on Windows that adds ~45 ms per POST
_session = requests.Session()
_gpu_lock = threading.Lock()  # embedder / cross-encoder are shared across agent threads


@dataclass
class Hit:
    id: str
    title: str
    abstract: str
    score: float
    year: int = 0
    source: str = ""
    authors: list | None = None


# Lucene's default English stopword set (what ES's `english` analyzer removes), for the stopword ablation
STOP = set("a an and are as at be but by for if in into is it no not of on or such that the their then there these "
           "they this to was will with".split())


def drop_stopwords(q: str) -> str:
    return " ".join(w for w in q.split() if w.lower().strip("?,.!") not in STOP)


def clean_query(q: str) -> str:
    """userQuery() parses Vespa query syntax; '*' (prefix) and 'x:y' (field) in raw text break or change it."""
    return " ".join(q.replace("*", " ").replace(":", " ").split())


def _source_filter(sources):
    if not sources:
        return ""
    return " and (" + " or ".join(f'source contains "{s}"' for s in sources) + ")"


def vespa_query(method: str, query: str, k: int = 100, sources=None, qvec=None, target_hits: int | None = None,
                extra: dict | None = None, timeout: float = 10.0, summary: str = "default"):
    flt = _source_filter(sources)
    th = target_hits or max(k, 100)
    body = {"hits": k, "query": clean_query(query), "timeout": f"{timeout}s", "presentation.summary": summary,
            "ranking.softtimeout.enable": "false"}
    nn = f"({{targetHits:{th}}}nearestNeighbor(embedding, q))"
    if method in ("bm25", "bm25_title2"):
        body["yql"] = f"select * from paper where userQuery(){flt}"
        body["ranking"] = method
        body["type"] = "weakAnd"
    elif method == "bm25_or":  # exact OR retrieval (no weakAnd pruning), for the weakAnd ablation
        body["yql"] = f"select * from paper where userQuery(){flt}"
        body["ranking"] = "bm25"
        body["type"] = "any"
    elif method in ("bm25_sw", "bm25_or_sw"):  # stopwords removed client-side (ES english-analyzer parity)
        body["query"] = drop_stopwords(body["query"])
        body["yql"] = f"select * from paper where userQuery(){flt}"
        body["ranking"] = "bm25"
        body["type"] = "any" if method == "bm25_or_sw" else "weakAnd"
    elif method == "bm25_wand1k":  # weakAnd with a 10x larger target
        body["yql"] = f"select * from paper where ({{targetHits:1000}}userQuery()){flt}"
        body["ranking"] = "bm25"
        body["type"] = "weakAnd"
    elif method == "dense":
        body["yql"] = f"select * from paper where {nn}{flt}"
        body["ranking"] = "dense"
    elif method in ("hybrid_linear", "hybrid_rrf"):
        body["yql"] = f"select * from paper where ({{targetHits:{th}}}userQuery() or {nn}){flt}"
        body["ranking"] = method
        body["type"] = "weakAnd"
    else:
        raise ValueError(method)
    if not method.startswith("bm25"):
        body["input.query(q)"] = list(map(float, qvec))
    if extra:
        body.update(extra)
    r = _session.post(VESPA, json=body, timeout=timeout + 5)
    r.raise_for_status()
    root = r.json()["root"]
    if "errors" in root:
        raise RuntimeError(root["errors"])
    hits = []
    for c in root.get("children", []):
        f = c["fields"]
        hits.append(Hit(f["id"], f.get("title", ""), f.get("abstract", ""), c["relevance"], f.get("year", 0),
                        f.get("source", ""), f.get("authors")))
    return hits


class Searcher:
    def __init__(self, reranker_name: str = "BAAI/bge-reranker-base", rerank_n: int = 50,
                 rerank_base: str = "hybrid_rrf", extra: dict | None = None):
        self.reranker_name = reranker_name
        self.rerank_n = rerank_n
        self.rerank_base = rerank_base  # first-stage profile under the cross-encoder
        self.extra = extra or {}  # extra Vespa params, e.g. {"input.query(wl)": 0.5}
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_name, max_length=384,
                                          device="cuda" if torch.cuda.is_available() else "cpu")
            if self._reranker.model.device.type == "cuda":
                self._reranker.model.half()
        return self._reranker

    def search(self, query: str, method: str = "hybrid_rrf", k: int = 10, sources=None, qvec=None,
               summary: str = "default"):
        """summary='short' returns ids/titles only (used by retrieval eval); rerank always needs abstracts."""
        t = {"embed_ms": 0.0, "vespa_ms": 0.0, "rerank_ms": 0.0}
        base = self.rerank_base if method == "hybrid_rerank" else method
        if not base.startswith("bm25") and qvec is None:
            t0 = time.perf_counter()
            with _gpu_lock:
                qvec = embed_queries([query])[0]
            t["embed_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        n = max(k, self.rerank_n) if method == "hybrid_rerank" else k
        if method == "hybrid_rerank" and summary == "short":
            # fetch full text only for the head that gets reranked
            hits = vespa_query(base, query, k=self.rerank_n, sources=sources, qvec=qvec, extra=self.extra)
            if n > self.rerank_n:
                tail = vespa_query(base, query, k=n, sources=sources, qvec=qvec, summary="short", extra=self.extra)
                hits = hits + tail[self.rerank_n:]
        else:
            hits = vespa_query(base, query, k=n, sources=sources, qvec=qvec, summary=summary, extra=self.extra)
        t["vespa_ms"] = (time.perf_counter() - t0) * 1000
        if method == "hybrid_rerank" and hits:
            t0 = time.perf_counter()
            head = hits[:self.rerank_n]
            with _gpu_lock:
                scores = self.reranker.predict([(query, f"{h.title}. {h.abstract}") for h in head], batch_size=64,
                                               show_progress_bar=False)
            for h, s in zip(head, scores):
                h.score = float(s)
            head.sort(key=lambda h: -h.score)
            hits = head + hits[self.rerank_n:]
            t["rerank_ms"] = (time.perf_counter() - t0) * 1000
        t["total_ms"] = t["embed_ms"] + t["vespa_ms"] + t["rerank_ms"]
        return hits[:k], t
