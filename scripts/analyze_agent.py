"""Phase 2 summary of agent runs -> results/agent/summary.json + results/tables/agent.md

python scripts/analyze_agent.py runs/agent/*.jsonl
Per config: judge scores (mean, bootstrap CI), by question type, LitSearch gold-paper recall
(in retrieved passages and in cited passages), cost per query (token-based), latency.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute import llm  # noqa: E402
from citeroute.eval.metrics import bootstrap_ci  # noqa: E402


_norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())[:80]  # noqa: E731
GOLD_TITLES = {}


def gold_titles(ids):
    """LitSearch gold papers often also exist as arXiv copies; match by id OR normalized title."""
    if not GOLD_TITLES:
        for l in open(ROOT / "data/processed/docs_litsearch.jsonl", encoding="utf-8"):
            d = json.loads(l)
            GOLD_TITLES[d["id"]] = _norm(d["title"])
    return [GOLD_TITLES.get(i, i) for i in ids]


def gold_hit(r, cited_only=False):
    ps = [p for p in r["passages"] if not cited_only or p["id"] in r["cited_ids"]]
    ids, titles = {p["id"] for p in ps}, {_norm(p["title"]) for p in ps}
    g = r["gold_ids"]
    return sum(i in ids or t in titles for i, t in zip(g, gold_titles(g))) / len(g)


def summarize(rows, key="judge"):
    ok = [r for r in rows if not r.get("error") and r.get(key) and r[key].get("overall") is not None]
    out = {"n": len(rows), "errors": sum(bool(r.get("error")) for r in rows)}
    for c in ("overall", "groundedness", "citation_quality", "relevance", "completeness"):
        v = [r[key][c] for r in ok]
        out[c] = round(st.mean(v), 3) if v else None
        if c == "overall" and v:
            out["overall_ci95"] = [round(x, 3) for x in bootstrap_ci(v)]
            out["pass_rate>=4"] = round(sum(x >= 4 for x in v) / len(v), 3)
    lit = [r for r in rows if r.get("gold_ids") and not r.get("error")]
    if lit:
        out["lit_gold_in_passages"] = round(st.mean(gold_hit(r) for r in lit), 3)
        out["lit_gold_cited"] = round(st.mean(gold_hit(r, True) for r in lit), 3)
    costs = [sum(llm.price(c["model"], c["in"], c["out"]) for c in r["calls"]) for r in rows if r.get("calls")]
    out["api_cost_per_query"] = round(st.mean(costs), 6) if costs else None
    out["tokens_in_per_query"] = round(st.mean(sum(c["in"] for c in r["calls"]) for r in rows if r.get("calls")), 0)
    out["tokens_out_per_query"] = round(st.mean(sum(c["out"] for c in r["calls"]) for r in rows if r.get("calls")), 0)
    out["latency_s_p50"] = round(st.median(r["total_s"] for r in rows), 2)
    out["n_llm_calls_mean"] = round(st.mean(len(r["calls"]) for r in rows), 2)
    return out


def main():
    files = sys.argv[1:]
    res = {}
    for f in files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        name = Path(f).stem
        res[name] = {"all": summarize(rows)}
        for t in sorted({r["type"] for r in rows}):
            res[name][t] = summarize([r for r in rows if r["type"] == t])
        for sp in ("dev", "test"):
            res[name]["split_" + sp] = summarize([r for r in rows if r["split"] == sp])
        if any(r.get("judge2") for r in rows):
            res[name]["judge2_all"] = summarize(rows, "judge2")
    (ROOT / "results/agent").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / "results/agent/summary.json", "w"), indent=1)
    lines = ["| config | n | judge overall [95% CI] | pass@4 | grounded | citation | complete | lit gold in passages | lit gold cited | API $/query | p50 latency s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, d in res.items():
        a = d["all"]
        lines.append(f"| {name} | {a['n']} | {a['overall']} [{a['overall_ci95'][0]}, {a['overall_ci95'][1]}] | {a['pass_rate>=4']} | "
                     f"{a['groundedness']} | {a['citation_quality']} | {a['completeness']} | {a.get('lit_gold_in_passages')} | "
                     f"{a.get('lit_gold_cited')} | {a['api_cost_per_query']:.5f} | {a['latency_s_p50']} |")
    lines += ["", "By question type (judge overall, primary judge):", "",
              "| config | lookup | comparison | recent | multihop |", "|---|---:|---:|---:|---:|"]
    for name, d in res.items():
        lines.append(f"| {name} | " + " | ".join(str(d.get(t, {}).get("overall")) for t in ("lookup", "comparison", "recent", "multihop")) + " |")
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/agent.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
