"""Judge validation without human labels: primary judge (gpt-5-mini) vs second judge (deepseek-v4.1-flash,
a different model family) on every Phase 2 answer.

python scripts/judge_agreement.py   (make judge-agreement)
Output: results/judge_agreement_all_answers.json
Metrics: Spearman rho, quadratic-weighted Cohen's kappa on 1-5, Cohen's kappa on pass (>=4), exact agreement.
"""
import json
from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]


def agree(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 5:
        return {"n": len(pairs)}
    x, y = zip(*pairs)
    xi, yi = [int(round(v)) for v in x], [int(round(v)) for v in y]
    return {"n": len(pairs), "spearman": round(float(spearmanr(x, y).statistic), 3),
            "kappa_quadratic": round(float(cohen_kappa_score(xi, yi, weights="quadratic", labels=[1, 2, 3, 4, 5])), 3),
            "kappa_pass>=4": round(float(cohen_kappa_score([v >= 4 for v in xi], [v >= 4 for v in yi])), 3),
            "exact": round(sum(p == q for p, q in zip(xi, yi)) / len(xi), 3),
            "mean_a": round(sum(x) / len(x), 3), "mean_b": round(sum(y) / len(y), 3)}


def main():
    rows = []
    for f in sorted((ROOT / "runs/agent").glob("*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]
    rows = [r for r in rows if r.get("judge") and r.get("judge2")]
    out = {c: agree([r["judge"][c] for r in rows], [r["judge2"][c] for r in rows])
           for c in ("overall", "groundedness", "citation_quality", "completeness", "relevance")}
    out["n_answers"] = len(rows)
    out["judges"] = {"judge1": "gpt-5-mini", "judge2": "deepseek-v4.1-flash-1017"}
    out["note"] = "no human labels; judge-vs-judge agreement only"
    json.dump(out, open(ROOT / "results/judge_agreement_all_answers.json", "w"), indent=1)
    print("| criterion | n | Spearman | kappa (quadratic) | kappa (pass>=4) | exact |\n|---|---:|---:|---:|---:|---:|")
    for c in ("overall", "groundedness", "citation_quality", "completeness", "relevance"):
        v = out[c]
        print(f"| {c} | {v['n']} | {v['spearman']} | {v['kappa_quadratic']} | {v['kappa_pass>=4']} | {v['exact']} |")


if __name__ == "__main__":
    main()
