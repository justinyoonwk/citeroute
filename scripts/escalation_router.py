"""Escalation routing simulated offline from the grid logs (no training, so no train/test leakage):
draft with the cheap config, verify its citations, escalate to the strong config if the draft's
verifier-measured citation recall is below tau. Cost = cheap draft + verification + (escalated) strong run.

python scripts/escalation_router.py --cheap hybrid__local__off --strong hybrid__haiku__off
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_router import load_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cheap", default="hybrid__local__off")
    ap.add_argument("--strong", default="hybrid__haiku__off")
    ap.add_argument("--bar", type=float, default=4.0)
    a = ap.parse_args()
    rows, configs, qids = load_grid(0.30 / 3600)
    cheap_on = a.cheap.replace("__off", "__on")
    # verification cost of the draft = what the verifier stage of the cheap __on config spent (API + NLI GPU)
    ver_cost = np.array([rows[q][cheap_on]["cost"] - rows[q][a.cheap]["cost"] for q in qids])
    ver_cost = np.clip(ver_cost, 0, None) * 0.5  # only the first verification pass, not the revise / re-check
    qc = np.array([rows[q][a.cheap]["q"] for q in qids]); qs_ = np.array([rows[q][a.strong]["q"] for q in qids])
    cc = np.array([rows[q][a.cheap]["cost"] for q in qids]); cs = np.array([rows[q][a.strong]["cost"] for q in qids])
    cr = np.array([rows[q][a.cheap]["cr"] for q in qids])
    res = []
    for tau in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]:
        esc = cr < tau
        q = np.where(esc, qs_, qc)
        cost = cc + ver_cost + esc * cs
        res.append({"tau": tau, "escalated": float(esc.mean()), "quality": float(q.mean()), "pass": float((q >= a.bar).mean()),
                    "cost": float(cost.mean())})
    base = {"cheap_only": {"quality": float(qc.mean()), "pass": float((qc >= a.bar).mean()), "cost": float(cc.mean())},
            "strong_only": {"quality": float(qs_.mean()), "pass": float((qs_ >= a.bar).mean()), "cost": float(cs.mean())}}
    # signal check: does the draft's citation recall separate passing from failing cheap answers?
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(qc >= a.bar, cr)
    out = {"cheap": a.cheap, "strong": a.strong, "bar": a.bar, "n": len(qids), "auc_draft_cit_recall_vs_pass": round(float(auc), 3),
           "points": res, "baselines": base,
           "note": "offline simulation from grid logs; verification cost approximated as half of the cheap config's verify-on overhead"}
    (ROOT / "results/router").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / f"results/router/escalation_{a.cheap}_to_{a.strong}.json", "w"), indent=1)
    print(f"AUC(draft citation recall -> cheap answer passes) = {auc:.3f}")
    for k, v in base.items():
        print(f"{k:12s} pass {v['pass']:.3f} quality {v['quality']:.3f} cost {v['cost']*1000:.3f}e-3")
    for r in res:
        print(f"tau {r['tau']:4.2f} escalate {r['escalated']:.2f} pass {r['pass']:.3f} quality {r['quality']:.3f} cost {r['cost']*1000:.3f}e-3")


if __name__ == "__main__":
    main()
