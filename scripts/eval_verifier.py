"""Evaluate citation verifiers on SciFact (claim, cited abstract) pairs.

Gold label per pair: SUPPORT -> supported; CONTRADICT -> unsupported; cited doc without rationale (NEI) -> unsupported.
SciFact has no 'partially' label, so the main metric is binary: positive = supported.
'partially' predictions count as not-supported (strict, ALCE-like) in the main numbers.

Splits: thresholds are tuned on SciFact *train* claims; numbers are reported on SciFact *dev* claims
(SciFact test labels are not public).

python scripts/eval_verifier.py tune      # NLI threshold + cascade band on train (no API)
python scripts/eval_verifier.py eval --llm gemini-2.5-flash-lite [--limit N]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute import llm  # noqa: E402
from citeroute.verify.verifier import CascadeVerifier, LLMVerifier, NLIVerifier  # noqa: E402

R = ROOT / "data/raw/scifact_release/data"


def load_pairs(split):
    corpus = {}
    for line in open(R / "corpus.jsonl", encoding="utf-8"):
        d = json.loads(line)
        corpus[d["doc_id"]] = d["title"] + ". " + " ".join(d["abstract"])
    pairs = []
    for line in open(R / f"claims_{split}.jsonl", encoding="utf-8"):
        c = json.loads(line)
        for did in c.get("cited_doc_ids", []):
            ev = c.get("evidence", {}).get(str(did))
            gold = "unsupported"
            if ev:
                gold = "supported" if ev[0]["label"] == "SUPPORT" else "unsupported"
                sub = "contradict" if ev[0]["label"] == "CONTRADICT" else "support"
            else:
                sub = "nei"
            pairs.append({"claim_id": c["id"], "doc_id": did, "premise": corpus[did], "hypothesis": c["claim"],
                          "gold": gold, "kind": sub})
    return pairs


def prf(preds, golds):
    tp = sum(p == "supported" and g == "supported" for p, g in zip(preds, golds))
    fp = sum(p == "supported" and g != "supported" for p, g in zip(preds, golds))
    fn = sum(p != "supported" and g == "supported" for p, g in zip(preds, golds))
    acc = sum((p == "supported") == (g == "supported") for p, g in zip(preds, golds)) / len(golds)
    P = tp / (tp + fp) if tp + fp else 0.0
    Rc = tp / (tp + fn) if tp + fn else 0.0
    F = 2 * P * Rc / (P + Rc) if P + Rc else 0.0
    return {"precision": round(P, 4), "recall": round(Rc, 4), "f1": round(F, 4), "accuracy": round(acc, 4)}


def tune():
    pairs = load_pairs("train")
    nli = NLIVerifier()
    t0 = time.time()
    ps = nli.probs([(p["premise"], p["hypothesis"]) for p in pairs])
    print(f"NLI on {len(pairs)} train pairs: {time.time() - t0:.0f}s")
    golds = [p["gold"] for p in pairs]
    best = max(((t, prf(["supported" if pe >= t else "unsupported" for pe, _ in ps], golds)["f1"])
                for t in [x / 100 for x in range(5, 100, 5)]), key=lambda x: x[1])
    # cascade band: smallest band such that the NLI-decided pairs have >= 0.9 accuracy
    bands = []
    for lo in (0.01, 0.02, 0.05, 0.1, 0.2):
        for hi in (0.8, 0.9, 0.95, 0.98, 0.99):
            dec = [(pe, g) for (pe, _), g in zip(ps, golds) if pe <= lo or pe >= hi]
            if not dec:
                continue
            acc = sum((pe >= hi) == (g == "supported") for pe, g in dec) / len(dec)
            bands.append({"lo": lo, "hi": hi, "nli_decided_frac": round(len(dec) / len(ps), 3), "nli_decided_acc": round(acc, 4)})
    ok = [b for b in bands if b["nli_decided_acc"] >= 0.9]
    band = max(ok, key=lambda b: b["nli_decided_frac"]) if ok else max(bands, key=lambda b: b["nli_decided_acc"])
    out = {"nli_model": nli.name, "train_pairs": len(pairs), "nli_threshold": best[0], "nli_train_f1": best[1],
           "cascade_band": band, "all_bands": bands}
    (ROOT / "results/verifier").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "results/verifier/tuning_train.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "all_bands"}, indent=1))


def evaluate(llm_model, limit=None):
    tun = json.load(open(ROOT / "results/verifier/tuning_train.json"))
    pairs = load_pairs("dev")
    if limit:
        random.Random(0).shuffle(pairs)
        pairs = pairs[:limit]
    golds = [p["gold"] for p in pairs]
    X = [(p["premise"], p["hypothesis"]) for p in pairs]
    nli = NLIVerifier(t_sup=tun["nli_threshold"], t_part=tun["nli_threshold"] / 3)
    res = {}
    spent0 = llm.spent_usd()
    t0 = time.time()
    r_nli = nli.verify_many(X)
    res["nli"] = {**prf([r["label"] for r in r_nli], golds), "api_cost": 0.0, "llm_calls": 0,
                  "ms_per_pair": round((time.time() - t0) * 1000 / len(X), 2)}
    lv = LLMVerifier(llm_model)
    t0 = time.time()
    r_llm = lv.verify_many(X)
    res[f"llm:{llm_model}"] = {**prf([r["label"] for r in r_llm], golds), "llm_calls": len(X),
                               "api_cost": round(sum(r["cost"] for r in r_llm), 5),
                               "ms_per_pair": round((time.time() - t0) * 1000 / len(X), 2),
                               "label_dist": {l: sum(r["label"] == l for r in r_llm) for l in ("supported", "partially", "unsupported")}}
    b = tun["cascade_band"]
    cv = CascadeVerifier(nli, lv, lo=b["lo"], hi=b["hi"])
    t0 = time.time()
    r_c = cv.verify_many(X)
    n_llm = sum("llm" in r["backend"] for r in r_c)
    # cost of the cascade = the LLM share (computed from uncached prices, since the LLM-only run warmed the cache)
    llm_cost_per_pair = res[f"llm:{llm_model}"]["api_cost"] / len(X)
    res[f"cascade(nli->{llm_model})"] = {**prf([r["label"] for r in r_c], golds), "llm_calls": n_llm,
                                         "llm_frac": round(n_llm / len(X), 3),
                                         "api_cost_est": round(n_llm * llm_cost_per_pair, 5),
                                         "band": b, "ms_per_pair": round((time.time() - t0) * 1000 / len(X), 2)}
    by_kind = {}
    for name, rr in (("nli", r_nli), ("llm", r_llm), ("cascade", r_c)):
        for kind in ("support", "contradict", "nei"):
            idx = [i for i, p in enumerate(pairs) if p["kind"] == kind]
            by_kind.setdefault(name, {})[kind] = {"n": len(idx), "pred_supported_rate":
                                                  round(sum(rr[i]["label"] == "supported" for i in idx) / max(1, len(idx)), 3)}
    out = {"split": "dev", "n_pairs": len(X), "n_supported": golds.count("supported"), "results": res,
           "by_kind": by_kind, "api_spent_this_run": round(llm.spent_usd() - spent0, 5),
           "date": time.strftime("%Y-%m-%d %H:%M")}
    tag = llm_model.replace("/", "_")
    json.dump(out, open(ROOT / f"results/verifier/scifact_dev_{tag}.json", "w"), indent=1)
    rows = [(k, v) for k, v in res.items()]
    for k, v in rows:
        print(f"{k:45s} P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} acc {v['accuracy']:.3f} "
              f"llm_calls {v.get('llm_calls')} cost {v.get('api_cost', v.get('api_cost_est'))}")
    # keep per-pair predictions for failure analysis
    with open(ROOT / f"results/verifier/scifact_dev_{tag}_pairs.jsonl", "w", encoding="utf-8") as f:
        for p, a, b_, c in zip(pairs, r_nli, r_llm, r_c):
            f.write(json.dumps({"claim_id": p["claim_id"], "doc_id": p["doc_id"], "gold": p["gold"], "kind": p["kind"],
                                "nli": a["label"], "p_entail": round(a["p_entail"], 4), "llm": b_["label"],
                                "cascade": c["label"], "cascade_backend": c["backend"]}) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tune", "eval"])
    ap.add_argument("--llm", default="gemini-2.5-flash-lite")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    tune() if a.cmd == "tune" else evaluate(a.llm, a.limit)
