"""Offline A/B test of two ranking configs with team-draft interleaving and an LLM as a simulated user.

This is a SIMULATION: the "user" is gemini-2.5-flash-lite choosing which results it would open.
python scripts/interleave_ab.py --a hybrid_linear --b hybrid_rerank --queries litsearch_test --sources litsearch
- team-draft interleaving (Radlinski et al. 2008): per query, a coin flip decides which ranker picks first in each
  round; each ranker adds its highest-ranked result not yet in the list; credit = clicks on each team's results.
- With --sources litsearch the LitSearch qrels exist, so we can check whether the simulated preference agrees
  with the offline nDCG@10 difference per query (validation of the simulated user).
Output: results/ab/<a>_vs_<b>_<queries>.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from citeroute import llm  # noqa: E402
from citeroute.eval.metrics import ndcg_at_k  # noqa: E402
from citeroute.search.client import Searcher  # noqa: E402

USER_SYS = """You are a computer science researcher looking for papers. You typed a search query and got the result list below.
Pick the results you would open because they look relevant to your query (zero, one, or several). Judge only from the titles and snippets.
Reply with JSON only: {"clicks": [result numbers]}"""
MODEL = "gemini-2.5-flash-lite"


def team_draft(ra, rb, k, rng):
    out, team, ia, ib = [], [], 0, 0
    seen = set()
    while len(out) < k and (ia < len(ra) or ib < len(rb)):
        first = "a" if rng.random() < 0.5 else "b"
        for t in (first, "b" if first == "a" else "a"):
            if len(out) >= k:
                break
            lst, i = (ra, ia) if t == "a" else (rb, ib)
            while i < len(lst) and lst[i].id in seen:
                i += 1
            if i < len(lst):
                out.append(lst[i]); team.append(t); seen.add(lst[i].id)
                i += 1
            if t == "a":
                ia = i
            else:
                ib = i
    return out, team


def binom_two_sided(wins, n):
    if n == 0:
        return 1.0
    k = max(wins, n - wins)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="hybrid_linear")
    ap.add_argument("--b", default="hybrid_rerank")
    ap.add_argument("--queries", default="litsearch_test", choices=["litsearch_test", "evalset"])
    ap.add_argument("--sources", default="litsearch")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = json.load(open(ROOT / "config/retrieval.json"))
    s = Searcher(cfg["reranker"], cfg["rerank_n"], cfg["rerank_base"], {"input.query(wl)": cfg["hybrid_wl"]})
    if a.queries == "litsearch_test":
        qs = [json.loads(l) for l in open(ROOT / "data/processed/queries_litsearch.jsonl", encoding="utf-8")]
        qs = [{"qid": q["qid"], "text": q["text"]} for q in qs if q["split"] == "test"]
        qrels = {}
        for line in open(ROOT / "data/processed/qrels_litsearch.tsv", encoding="utf-8"):
            q, d, r = line.rstrip("\n").split("\t")
            qrels.setdefault(q, {})[d] = int(r)
    else:
        qs = [{"qid": q["qid"], "text": q["question"]} for q in map(json.loads, open(ROOT / "config/evalset.jsonl", encoding="utf-8"))]
        qrels = {}
    qs = qs[:a.limit] if a.limit else qs
    sources = a.sources.split(",")
    rng = random.Random(0)
    lists = []
    for q in qs:  # retrieval is sequential (GPU), the LLM user calls are parallel
        ra, _ = s.search(q["text"], a.a, k=a.k, sources=sources)
        rb, _ = s.search(q["text"], a.b, k=a.k, sources=sources)
        inter, team = team_draft(ra, rb, a.k, rng)
        lists.append((q, ra, rb, inter, team))
    spent0 = llm.spent_usd()

    def judge(item):
        q, ra, rb, inter, team = item
        body = "\n".join(f"[{i + 1}] {h.title}\n    {' '.join(h.abstract.split()[:40])} ..." for i, h in enumerate(inter))
        r = llm.call(MODEL, f"Query: {q['text']}\n\nResults:\n{body}", USER_SYS, max_tokens=100, temperature=0.0, tag="p5.interleave")
        try:
            clicks = [int(c) for c in llm.parse_json(r.text).get("clicks", []) if 1 <= int(c) <= len(inter)]
        except (ValueError, TypeError, AttributeError):
            clicks = []
        ca = sum(team[c - 1] == "a" for c in clicks)
        cb = sum(team[c - 1] == "b" for c in clicks)
        rec = {"qid": q["qid"], "clicks": clicks, "credit_a": ca, "credit_b": cb,
               "winner": "a" if ca > cb else "b" if cb > ca else "tie", "click_positions": clicks,
               "cost_est": llm.price(MODEL, r.input_tokens, r.output_tokens)}
        if q["qid"] in qrels:
            rec["ndcg_a"] = ndcg_at_k([h.id for h in ra], qrels[q["qid"]])
            rec["ndcg_b"] = ndcg_at_k([h.id for h in rb], qrels[q["qid"]])
        return rec

    with ThreadPoolExecutor(8) as ex:
        recs = list(ex.map(judge, lists))
    wa = sum(r["winner"] == "a" for r in recs)
    wb = sum(r["winner"] == "b" for r in recs)
    ties = len(recs) - wa - wb
    out = {"a": a.a, "b": a.b, "queries": a.queries, "sources": sources, "n": len(recs), "wins_a": wa, "wins_b": wb,
           "ties": ties, "delta_ab": round((wa - wb) / max(1, wa + wb), 3), "p_value_sign_test": binom_two_sided(wa, wa + wb),
           "mean_clicks": round(sum(len(r["clicks"]) for r in recs) / len(recs), 2),
           "click_rate_by_position": [round(sum((i + 1) in r["clicks"] for r in recs) / len(recs), 3) for i in range(a.k)],
           "api_cost_est": round(sum(r["cost_est"] for r in recs), 5), "simulated_user": MODEL,
           "note": "simulation: LLM clicks stand in for users"}
    val = [r for r in recs if "ndcg_a" in r and abs(r["ndcg_a"] - r["ndcg_b"]) > 1e-9 and r["winner"] != "tie"]
    if val:
        agree = sum((r["ndcg_a"] > r["ndcg_b"]) == (r["winner"] == "a") for r in val)
        out["validation_vs_qrels"] = {"n_queries_with_ndcg_diff_and_winner": len(val), "agreement": round(agree / len(val), 3),
                                      "offline_ndcg_a": round(sum(r["ndcg_a"] for r in recs if "ndcg_a" in r) / len(recs), 4),
                                      "offline_ndcg_b": round(sum(r["ndcg_b"] for r in recs if "ndcg_b" in r) / len(recs), 4)}
    d = ROOT / "results/ab"
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": out, "per_query": recs}, open(d / f"{a.a}_vs_{a.b}_{a.queries}_{a.sources.replace(',', '+')}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
