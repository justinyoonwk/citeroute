"""Elasticsearch BM25 baseline with the same scoring shape as Vespa's `bm25` profile.

Vespa: bm25(title) + bm25(abstract), k1=1.2, b=0.75, weakAnd retrieval, Vespa default linguistics (stemming).
ES:    multi_match type=most_fields over title, abstract (sum of per-field BM25), k1=1.2, b=0.75,
       `english` analyzer (stemming + stopwords). Tokenizers differ, so scores are not identical.

python scripts/es_bm25.py index            # index litsearch, scidocs, scifact docs
python scripts/es_bm25.py eval --bench scifact --split test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from citeroute.eval.metrics import bootstrap_ci, evaluate  # noqa: E402

ES = "http://127.0.0.1:9200"
S = requests.Session()


def index(sources=("scifact", "scidocs", "litsearch"), fresh=True):
    if not fresh:
        return _index_sources(sources)
    S.delete(f"{ES}/papers")
    mapping = {"settings": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1",
                            "similarity": {"default": {"type": "BM25", "k1": 1.2, "b": 0.75}}},
               "mappings": {"properties": {"id": {"type": "keyword"}, "source": {"type": "keyword"},
                                           "title": {"type": "text", "analyzer": "english"},
                                           "abstract": {"type": "text", "analyzer": "english"}}}}
    S.put(f"{ES}/papers", json=mapping).raise_for_status()
    _index_sources(sources)


def _index_sources(sources):
    S.put(f"{ES}/papers/_settings", json={"index": {"refresh_interval": "-1"}})
    for src in sources:
        t0, buf, n = time.time(), [], 0
        for line in open(ROOT / f"data/processed/docs_{src}.jsonl", encoding="utf-8"):
            d = json.loads(line)
            buf.append(json.dumps({"index": {"_index": "papers", "_id": d["id"]}}))
            buf.append(json.dumps({"id": d["id"], "source": src, "title": d["title"], "abstract": d["abstract"]}))
            if len(buf) >= 4000:
                _bulk(buf); n += len(buf) // 2; buf = []
        if buf:
            _bulk(buf); n += len(buf) // 2
        print(f"indexed {src}: {n} docs in {time.time() - t0:.0f}s", flush=True)
    S.put(f"{ES}/papers/_settings", json={"index": {"refresh_interval": "1s"}})
    S.post(f"{ES}/papers/_refresh")
    S.post(f"{ES}/papers/_forcemerge?max_num_segments=1", timeout=600)


def _bulk(lines):
    r = S.post(f"{ES}/_bulk", data=("\n".join(lines) + "\n").encode("utf-8"),
               headers={"Content-Type": "application/x-ndjson"}, timeout=300)
    r.raise_for_status()
    if r.json().get("errors"):
        print("bulk errors", str(r.json())[:300])


def search(q, source, k=100):
    body = {"size": k, "_source": False, "query": {"bool": {
        "must": {"multi_match": {"query": q, "fields": ["title", "abstract"], "type": "most_fields"}},
        "filter": {"term": {"source": source}}}}}
    t0 = time.perf_counter()
    r = S.post(f"{ES}/papers/_search", json=body, timeout=30)
    dt = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    return [h["_id"] for h in r.json()["hits"]["hits"]], dt


def eval_bench(bench, split, tag=""):
    from eval_retrieval import load
    qs, qrels = load(bench, split)
    for q in qs[:5]:
        search(q["text"], bench)
    run, lat = {}, []
    for q in qs:
        ids, dt = search(q["text"], bench)
        run[q["qid"]] = ids
        lat.append(dt)
    ev = evaluate(run, qrels)
    per = ev.pop("per_query")
    res = {k: round(v, 4) for k, v in ev.items() if k != "n"}
    res.update({"ndcg@10_ci95": [round(x, 4) for x in bootstrap_ci([p["ndcg@10"] for p in per.values()])],
                "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
                "per_query_ndcg10": {q: round(p["ndcg@10"], 4) for q, p in per.items()}})
    f = ROOT / f"results/retrieval/{bench}_{split}.json"
    out = json.load(open(f)) if f.exists() else {"bench": bench, "split": split, "results": {}}
    out["results"]["es_bm25" + tag] = res
    json.dump(out, open(f, "w"), indent=1)
    print(f"{bench}/{split} es_bm25{tag} nDCG@10 {res['ndcg@10']:.4f} R@100 {res['recall@100']:.4f} "
          f"MRR@10 {res['mrr@10']:.4f} p50 {res['p50_ms']}ms p95 {res['p95_ms']}ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "add-arxiv", "eval"])
    ap.add_argument("--bench")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "index":
        index()
    elif a.cmd == "add-arxiv":  # same corpus size as Vespa (1.14M docs) for a fair latency comparison
        index(("arxiv",), fresh=False)
    else:
        eval_bench(a.bench, a.split, a.tag)
