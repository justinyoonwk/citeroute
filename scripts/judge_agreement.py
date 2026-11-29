"""Judge agreement: judge1 vs judge2 (always), and each judge vs human labels (when present).

Inputs
  labeling/judge_validation.csv          human_overall / human_groundedness (blank until labeled)
  labeling/judge_validation_scores.json  hidden LLM scores per item_id (kept out of the CSV so labeling is blind)
Output: results/judge_agreement.json + printed table.
Metrics: Spearman rho, quadratic-weighted Cohen's kappa on 1-5, Cohen's kappa on pass (>=4), exact agreement.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]


def agree(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and x == x and y == y]
    if len(pairs) < 5:
        return {"n": len(pairs)}
    x, y = zip(*pairs)
    xi, yi = [int(round(v)) for v in x], [int(round(v)) for v in y]
    rho = spearmanr(x, y).statistic
    return {"n": len(pairs), "spearman": round(float(rho), 3),
            "kappa_quadratic": round(float(cohen_kappa_score(xi, yi, weights="quadratic", labels=[1, 2, 3, 4, 5])), 3),
            "kappa_pass>=4": round(float(cohen_kappa_score([v >= 4 for v in xi], [v >= 4 for v in yi])), 3),
            "exact": round(sum(p == q for p, q in zip(xi, yi)) / len(xi), 3),
            "mean_a": round(sum(x) / len(x), 3), "mean_b": round(sum(y) / len(y), 3)}


def main():
    df = pd.read_csv(ROOT / "labeling/judge_validation.csv", dtype=str, keep_default_na=False)
    sc = json.load(open(ROOT / "labeling/judge_validation_scores.json"))
    out = {}
    for crit in ("overall", "groundedness"):
        j1 = [sc[i]["judge1"].get(crit) for i in df["item_id"]]
        j2 = [sc[i]["judge2"].get(crit) for i in df["item_id"]]
        hum = [float(v) if v else None for v in df[f"human_{crit}"]]
        out[crit] = {"judge1_vs_judge2": agree(j1, j2), "judge1_vs_human": agree(j1, hum),
                     "judge2_vs_human": agree(j2, hum)}
    out["n_items"] = len(df)
    out["n_human_labeled"] = int(sum(bool(v) for v in df["human_overall"]))
    out["judge1"], out["judge2"] = sc[df["item_id"][0]]["judge1"]["model"], sc[df["item_id"][0]]["judge2"]["model"]
    out["status"] = ("human labels present" if out["n_human_labeled"] >= 5 else
                     "NO HUMAN LABELS YET: only judge-judge agreement is meaningful (interim validation)")
    json.dump(out, open(ROOT / "results/judge_agreement.json", "w"), indent=1)
    print(f"items {out['n_items']}, human-labeled {out['n_human_labeled']} ({out['status']})")
    print(f"judge1={out['judge1']} judge2={out['judge2']}")
    print("| criterion | pair | n | Spearman | kappa (quadratic) | kappa (pass>=4) | exact |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for crit in ("overall", "groundedness"):
        for k, v in out[crit].items():
            if v.get("n", 0) >= 5:
                print(f"| {crit} | {k} | {v['n']} | {v['spearman']} | {v['kappa_quadratic']} | {v['kappa_pass>=4']} | {v['exact']} |")


if __name__ == "__main__" and "--all" not in sys.argv:
    main()


def all_runs():
    """judge1 vs judge2 on every Phase 2 answer (larger n than the labeling sample)."""
    rows = []
    for f in sorted((ROOT / "runs/agent").glob("*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]
    rows = [r for r in rows if r.get("judge") and r.get("judge2")]
    out = {c: agree([r["judge"][c] for r in rows], [r["judge2"][c] for r in rows])
           for c in ("overall", "groundedness", "citation_quality", "completeness", "relevance")}
    out["n_answers"] = len(rows)
    out["mean_by_config"] = {}
    for cfg in sorted({r["config"] for r in rows}):
        rs = [r for r in rows if r["config"] == cfg]
        out["mean_by_config"][cfg] = {"judge1": round(sum(r["judge"]["overall"] for r in rs) / len(rs), 3),
                                      "judge2": round(sum(r["judge2"]["overall"] for r in rs if r["judge2"]["overall"] is not None)
                                                      / sum(r["judge2"]["overall"] is not None for r in rs), 3)}
    json.dump(out, open(ROOT / "results/judge_agreement_all_answers.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and "--all" in sys.argv:
    all_runs()
