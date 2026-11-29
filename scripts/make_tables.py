"""Generate markdown result tables from results/*.json (all README numbers come from here).

python scripts/make_tables.py  -> results/tables/*.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"

METHOD_ORDER = ["es_bm25", "bm25", "dense", "hybrid_linear", "hybrid_rrf", "hybrid_rerank"]
METHOD_DESC = {
    "es_bm25": "Elasticsearch BM25 (english analyzer, most_fields)",
    "bm25": "Vespa BM25 (weakAnd, bm25(title)+bm25(abstract))",
    "dense": "Vespa HNSW, bge-small-en-v1.5",
    "hybrid_linear": "Vespa hybrid, normalized linear fusion",
    "hybrid_rrf": "Vespa hybrid, RRF (k=60)",
    "hybrid_rerank": "hybrid + cross-encoder rerank top-50",
}


def retrieval_table():
    rows = []
    benches = ["litsearch", "scifact", "scidocs"]
    data = {b: json.load(open(ROOT / f"results/retrieval/{b}_test.json")) for b in benches
            if (ROOT / f"results/retrieval/{b}_test.json").exists()}
    if not data:
        return
    lines = ["| method | " + " | ".join(f"{b} nDCG@10 | {b} R@100 | {b} MRR@10" for b in data) +
             " | p50 ms | p95 ms | GPU per query | API cost |",
             "|---|" + "---:|" * (3 * len(data) + 4)]
    for m in METHOD_ORDER:
        if not any(m in d["results"] for d in data.values()):
            continue
        cells = []
        p50s, p95s = [], []
        for b, d in data.items():
            r = d["results"].get(m)
            if r is None:
                cells += ["-", "-", "-"]
                continue
            lo, hi = r["ndcg@10_ci95"]
            cells += [f"{r['ndcg@10']:.3f} [{lo:.3f},{hi:.3f}]", f"{r['recall@100']:.3f}", f"{r['mrr@10']:.3f}"]
            p50s.append(r["p50_ms"]); p95s.append(r["p95_ms"])
        # latency reported from LitSearch test (the largest-text benchmark), others in the JSON
        lat = data.get("litsearch", next(iter(data.values())))["results"].get(m, {})
        gpu = "embed + rerank" if m == "hybrid_rerank" else ("embed" if m not in ("bm25", "es_bm25") else "none")
        lines.append(f"| {m} | " + " | ".join(cells) + f" | {lat.get('p50_ms', '-')} | {lat.get('p95_ms', '-')} | {gpu} | $0 |")
    meta = next(iter(data.values()))
    lines += ["", f"n queries: " + ", ".join(f"{b} {d['n_queries']}" for b, d in data.items()) +
              f". Latency: LitSearch test, sequential single-client queries, measured {meta.get('date', '')}."
              f" Reranker {meta.get('reranker')}, top-{meta.get('rerank_n')}. 95% CI: bootstrap over queries."]
    (T / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    T.mkdir(parents=True, exist_ok=True)
    retrieval_table()
