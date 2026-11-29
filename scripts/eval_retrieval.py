"""Evaluate rank profiles on a benchmark split; writes results/retrieval/<bench>_<split>.json.

python scripts/eval_retrieval.py --bench scifact --split test --methods bm25 dense hybrid_linear hybrid_rrf hybrid_rerank
Latency is measured end to end per query from this client (sequential, one query at a time),
split into embed / vespa / rerank.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute.eval.metrics import bootstrap_ci, evaluate  # noqa: E402
from citeroute.search.client import Searcher  # noqa: E402
from citeroute.search.embed import embed_queries  # noqa: E402

SOURCES = {"scifact": ["scifact"], "scidocs": ["scidocs"], "litsearch": ["litsearch"]}


def load(bench, split):
    qs = [json.loads(l) for l in open(ROOT / f"data/processed/queries_{bench}.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["split"] == split]
    fname = f"qrels_{bench}.tsv" if bench == "litsearch" else f"qrels_{bench}_{split}.tsv"
    qrels = {}
    for line in open(ROOT / "data/processed" / fname, encoding="utf-8"):
        q, d, r = line.rstrip("\n").split("\t")
        qrels.setdefault(q, {})[d] = int(r)
    qs = [q for q in qs if q["qid"] in qrels]
    return qs, {q["qid"]: qrels[q["qid"]] for q in qs}


def pct(xs, p):
    return float(np.percentile(xs, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid_linear", "hybrid_rrf", "hybrid_rerank"])
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--rerank-n", type=int, default=50)
    ap.add_argument("--rerank-base", default="hybrid_rrf")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", default="{}", help="json of extra Vespa query params, e.g. ranking weights")
    a = ap.parse_args()
    qs, qrels = load(a.bench, a.split)
    if a.limit:
        qs = qs[:a.limit]
        qrels = {q["qid"]: qrels[q["qid"]] for q in qs}
    s = Searcher(a.reranker, a.rerank_n, a.rerank_base, json.loads(a.extra))
    embed_queries(["warmup"])
    out = {"bench": a.bench, "split": a.split, "n_queries": len(qs), "date": dt.datetime.now().isoformat(timespec="seconds"),
           "embedder": "BAAI/bge-small-en-v1.5", "reranker": a.reranker, "rerank_n": a.rerank_n, "rerank_base": a.rerank_base, "extra": json.loads(a.extra), "results": {}}
    for m in a.methods:
        run, lat = {}, []
        # warm-up (JIT, caches, reranker load) not counted
        for q in qs[:5]:
            s.search(q["text"], m, k=100, sources=SOURCES[a.bench], summary="short")
        for q in qs:
            hits, t = s.search(q["text"], m, k=100, sources=SOURCES[a.bench], summary="short")
            run[q["qid"]] = [h.id for h in hits]
            lat.append(t)
        ev = evaluate(run, qrels)
        per = ev.pop("per_query")
        tot = [t["total_ms"] for t in lat]
        res = {**{k: round(v, 4) for k, v in ev.items() if k != "n"},
               "ndcg@10_ci95": [round(x, 4) for x in bootstrap_ci([p["ndcg@10"] for p in per.values()])],
               "p50_ms": round(pct(tot, 50), 1), "p95_ms": round(pct(tot, 95), 1),
               "embed_ms_mean": round(st.mean(t["embed_ms"] for t in lat), 2),
               "vespa_ms_mean": round(st.mean(t["vespa_ms"] for t in lat), 2),
               "rerank_ms_mean": round(st.mean(t["rerank_ms"] for t in lat), 2),
               "per_query_ndcg10": {q: round(p["ndcg@10"], 4) for q, p in per.items()}}
        out["results"][m + a.tag] = res
        print(f"{a.bench}/{a.split} {m + a.tag:18s} nDCG@10 {res['ndcg@10']:.4f} R@100 {res['recall@100']:.4f} "
              f"MRR@10 {res['mrr@10']:.4f} p50 {res['p50_ms']}ms p95 {res['p95_ms']}ms", flush=True)
    d = ROOT / "results/retrieval"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{a.bench}_{a.split}{a.tag}.json"
    if f.exists():  # merge methods into existing file
        old = json.load(open(f))
        old["results"].update(out["results"])
        out["results"] = old["results"]
    json.dump(out, open(f, "w"), indent=1)


if __name__ == "__main__":
    main()
