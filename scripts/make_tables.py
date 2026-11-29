"""Generate markdown result tables from results/*.json (all README numbers come from here).

python scripts/make_tables.py  -> results/tables/*.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results/tables"

METHOD_ORDER = ["es_bm25", "es_bm25_fullcorpus", "bm25", "dense", "hybrid_linear", "hybrid_rrf", "hybrid_rerank"]
METHOD_DESC = {
    "es_bm25": "Elasticsearch BM25 (english analyzer, most_fields), benchmark docs only (95k)",
    "es_bm25_fullcorpus": "Elasticsearch BM25, same 1.14M docs as Vespa",
    "bm25": "Vespa BM25 (weakAnd, bm25(title)+bm25(abstract))",
    "dense": "Vespa HNSW, bge-small-en-v1.5",
    "hybrid_linear": "Vespa hybrid, normalized linear fusion",
    "hybrid_rrf": "Vespa hybrid, RRF (k=60)",
    "hybrid_rerank": "hybrid_linear top-20 + bge-reranker-v2-m3",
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
        gpu = "embed + rerank" if m == "hybrid_rerank" else ("none" if "bm25" in m else "embed")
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


ALLOC = {"p0": 0.0, "p2": 8.0, "p3": 5.0, "p4": 11.0, "p5": 3.0}
PHASE_NAME = {"p0": "P0 API probes", "p2": "P2 agent + judges", "p3": "P3 verifier", "p4": "P4 router grid",
              "p5": "P5 interleaving A/B", "serve": "P5/P6 serving demo calls"}


def cost_table():
    import collections
    log = ROOT / "logs/cost.jsonl"
    if not log.exists():
        return
    ph = collections.defaultdict(lambda: [0.0, 0, 0])
    mdl = collections.defaultdict(lambda: [0.0, 0, 0, 0])
    for line in open(log, encoding="utf-8"):
        r = json.loads(line)
        p = r.get("tag", "misc").split(".")[0]
        if r.get("cached"):
            ph[p][2] += 1
            continue
        ph[p][0] += r["cost_usd"]; ph[p][1] += 1
        m = mdl[r["model"]]
        m[0] += r["cost_usd"]; m[1] += 1; m[2] += r["input_tokens"]; m[3] += r["output_tokens"]
    total = sum(v[0] for v in ph.values())
    lines = ["| phase | API cost (USD) | allocation | paid calls | cache hits |", "|---|---:|---:|---:|---:|"]
    for p in sorted(ph):
        lines.append(f"| {PHASE_NAME.get(p, p)} | {ph[p][0]:.2f} | {ALLOC.get(p, '-')} | {ph[p][1]} | {ph[p][2]} |")
    lines.append(f"| **total** | **{total:.2f}** | 30 (budget) | {sum(v[1] for v in ph.values())} | {sum(v[2] for v in ph.values())} |")
    lines += ["", "| model | API cost (USD) | paid calls | input tokens | output tokens |", "|---|---:|---:|---:|---:|"]
    for m, v in sorted(mdl.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"| {m} | {v[0]:.3f} | {v[1]} | {v[2]:,} | {v[3]:,} |")
    lines += ["", "Cost = logged tokens x Letsur list price (config/prices_letsur.json); local vLLM calls are $0. "
              "Cache hits cost nothing and are counted separately."]
    (T / "cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cost_table()
