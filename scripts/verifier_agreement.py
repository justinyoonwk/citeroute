"""Verifier validation on real agent answers.

build:  python scripts/verifier_agreement.py build --n 80 runs/agent/x.jsonl ...
        -> labeling/verifier_validation.csv (blind; statement + cited abstract)
           labeling/verifier_validation_preds.json (hidden: NLI / LLM / cascade labels)
score:  python scripts/verifier_agreement.py           (make verifier-agreement)
        -> results/verifier_agreement.json: each verifier vs human labels (3-way kappa, binary P/R/F1),
           and, before human labels exist, NLI vs LLM agreement (interim).
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
LAB = ["supported", "partially", "unsupported"]


def build(files, n):
    from citeroute.verify.citations import CITE, split_sentences, strip_cites
    from citeroute.verify.verifier import CascadeVerifier, LLMVerifier, NLIVerifier
    tun = json.load(open(ROOT / "results/verifier/tuning_train.json"))
    items = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error") or not r.get("answer"):
                continue
            by_n = {p["n"]: p for p in r["passages"]}
            for s in split_sentences(r["answer"]):
                for c in dict.fromkeys(int(x) for x in CITE.findall(s)):
                    if c in by_n:
                        items.append({"qid": r["qid"], "config": r["config"], "statement": strip_cites(s),
                                      "cited_abstract": f"{by_n[c]['title']}. {by_n[c]['abstract']}",
                                      "answer_context": r["answer"]})
    rng = random.Random(0)
    rng.shuffle(items)
    items = items[:n]
    pairs = [(it["cited_abstract"], it["statement"]) for it in items]
    nli = NLIVerifier(t_sup=tun["nli_threshold"], t_part=tun["nli_threshold"] / 3)
    lv = LLMVerifier("gemini-2.5-flash-lite", tag="p3.verifier_validation")
    b = tun["cascade_band"]
    preds = {"nli": nli.verify_many(pairs), "llm": lv.verify_many(pairs),
             "cascade": CascadeVerifier(nli, lv, b["lo"], b["hi"]).verify_many(pairs)}
    rows, hidden = [], {}
    path = ROOT / "labeling/verifier_validation.csv"
    old = {}
    if path.exists():
        o = pd.read_csv(path, dtype=str, keep_default_na=False)
        old = {r["item_id"]: r for _, r in o.iterrows()}
    for i, it in enumerate(items):
        iid = hashlib.sha1(f"{it['qid']}|{it['config']}|{it['statement']}|{it['cited_abstract'][:50]}".encode()).hexdigest()[:10]
        prev = old.get(iid, {})
        rows.append({"item_id": iid, "statement": it["statement"], "cited_abstract": it["cited_abstract"],
                     "answer_context": it["answer_context"], "human_label": prev.get("human_label", ""),
                     "human_note": prev.get("human_note", "")})
        hidden[iid] = {k: preds[k][i]["label"] for k in preds} | {"p_entail": preds["nli"][i]["p_entail"],
                                                                 "config": it["config"], "qid": it["qid"]}
    pd.DataFrame(rows).to_csv(path, index=False)
    json.dump(hidden, open(ROOT / "labeling/verifier_validation_preds.json", "w"), indent=1)
    print(f"wrote {len(rows)} pairs")


def binary(pred, gold):
    tp = sum(p == "supported" and g == "supported" for p, g in zip(pred, gold))
    fp = sum(p == "supported" and g != "supported" for p, g in zip(pred, gold))
    fn = sum(p != "supported" and g == "supported" for p, g in zip(pred, gold))
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    return {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / (P + R), 3) if P + R else 0}


def score():
    df = pd.read_csv(ROOT / "labeling/verifier_validation.csv", dtype=str, keep_default_na=False)
    hid = json.load(open(ROOT / "labeling/verifier_validation_preds.json"))
    ids = list(df["item_id"])
    out = {"n_items": len(ids), "n_human_labeled": int((df["human_label"] != "").sum())}
    p = {k: [hid[i][k] for i in ids] for k in ("nli", "llm", "cascade")}
    out["interim_nli_vs_llm"] = {"kappa_3way": round(float(cohen_kappa_score(p["nli"], p["llm"], labels=LAB)), 3),
                                 "agree_binary": round(sum((a == "supported") == (b == "supported") for a, b in zip(p["nli"], p["llm"])) / len(ids), 3)}
    out["label_dist"] = {k: {l: v.count(l) for l in LAB} for k, v in p.items()}
    lab = [(i, h) for i, h in zip(ids, df["human_label"]) if h in LAB]
    if len(lab) >= 5:
        idx = [ids.index(i) for i, _ in lab]
        gold = [h for _, h in lab]
        for k in p:
            pr = [p[k][j] for j in idx]
            out[f"{k}_vs_human"] = {"n": len(gold), "kappa_3way": round(float(cohen_kappa_score(pr, gold, labels=LAB)), 3),
                                    **binary(pr, gold)}
        out["status"] = "human labels present"
    else:
        out["status"] = "NO HUMAN LABELS YET: only NLI-vs-LLM agreement (interim)"
    json.dump(out, open(ROOT / "results/verifier_agreement.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        ap = argparse.ArgumentParser()
        ap.add_argument("files", nargs="+")
        ap.add_argument("--n", type=int, default=80)
        a = ap.parse_args(sys.argv[2:])
        build(a.files, a.n)
    else:
        score()
