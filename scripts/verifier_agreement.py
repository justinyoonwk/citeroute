"""Verifier validation on real agent answers without human labels: agreement between the NLI verifier,
the LLM verifier (gemini-2.5-flash-lite) and the cascade on 80 (sentence, cited abstract) pairs sampled from
Phase 2 answers. Predictions: results/verifier/agent_pairs_nli_vs_llm_preds.json.

python scripts/verifier_agreement.py   (make verifier-agreement)
"""
import json
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
LAB = ["supported", "partially", "unsupported"]


def main():
    hid = json.load(open(ROOT / "results/verifier/agent_pairs_nli_vs_llm_preds.json"))
    ids = sorted(hid)
    p = {k: [hid[i][k] for i in ids] for k in ("nli", "llm", "cascade")}
    out = {"n_pairs": len(ids), "label_dist": {k: {l: v.count(l) for l in LAB} for k, v in p.items()}}
    for a, b in (("nli", "llm"), ("nli", "cascade"), ("llm", "cascade")):
        out[f"{a}_vs_{b}"] = {"kappa_3way": round(float(cohen_kappa_score(p[a], p[b], labels=LAB)), 3),
                              "agree_binary_supported": round(sum((x == "supported") == (y == "supported")
                                                                  for x, y in zip(p[a], p[b])) / len(ids), 3)}
    out["note"] = "no human labels; verifier-vs-verifier agreement only"
    json.dump(out, open(ROOT / "results/verifier_agreement.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
