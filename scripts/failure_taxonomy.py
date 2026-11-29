"""Phase 3 failure taxonomy of unsupported citations in agent answers.

For each sentence the verifier marked unsupported / partially (before the verifier loop), an LLM classifier
(gpt-5-mini, different family from the generators) assigns one failure type given the sentence, its cited
abstracts and the other retrieved abstracts:
  wrong_doc        the claim is supported by a different retrieved abstract than the one cited
  overgeneralize   the cited abstract supports a narrower / weaker claim
  number_distort   a number, metric or comparison direction differs from the abstract
  no_evidence      no retrieved abstract supports the claim (outside knowledge or invention)
  verifier_error   the cited abstract actually supports the claim (verifier false negative)
  other
python scripts/failure_taxonomy.py runs/grid/hybrid__haiku__off.jsonl ... [--n 120]
Output: results/verifier/failure_taxonomy.json (counts + examples) and per-item jsonl.
"""
import argparse
import collections
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute import llm  # noqa: E402
from citeroute.verify.citations import CITE, split_sentences, strip_cites  # noqa: E402

TYPES = ["wrong_doc", "overgeneralize", "number_distort", "no_evidence", "verifier_error", "other"]
SYS = """You diagnose why a sentence in a research answer is not supported by the paper abstract(s) it cites.
Types:
- wrong_doc: another abstract in the list supports the claim, but the cited one does not.
- overgeneralize: the cited abstract supports only a narrower, weaker, or more hedged version of the claim.
- number_distort: a number, metric, dataset, or direction of a comparison differs from the abstract.
- no_evidence: none of the listed abstracts supports the claim.
- verifier_error: the cited abstract does support the claim as written.
- other: none of the above.
Reply with JSON only: {"type": "<one type>", "explanation": "<= 25 words"}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    items = []
    for f in a.files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error") or "check_verdicts" not in r:
                continue
            sents = split_sentences(r["answer"])
            if len(sents) != len(r["check_verdicts"]):
                continue
            by_n = {p["n"]: p for p in r["passages"]}
            for s, v in zip(sents, r["check_verdicts"]):
                if v in ("unsupported", "partially"):
                    cites = [int(x) for x in CITE.findall(s) if int(x) in by_n]
                    items.append({"qid": r["qid"], "config": f"{r['retrieval']}__{r['llm']}", "verdict": v,
                                  "sentence": strip_cites(s), "cites": cites, "passages": r["passages"]})
    random.Random(0).shuffle(items)
    items = items[:a.n]

    def classify(it):
        cited = "\n\n".join(f"[{n}] {it['passages'][n - 1]['title']}. {it['passages'][n - 1]['abstract']}"
                            for n in it["cites"] if 0 < n <= len(it["passages"]))
        others = "\n".join(f"[{p['n']}] {p['title']}. {' '.join(p['abstract'].split()[:80])}" for p in it["passages"]
                           if p["n"] not in it["cites"])
        user = f"Sentence: {it['sentence']}\n\nCited abstract(s):\n{cited}\n\nOther retrieved abstracts (truncated):\n{others}"
        r = llm.call("gpt-5-mini", user, SYS, max_tokens=1500, temperature=None, reasoning="low", tag="p3.taxonomy")
        try:
            d = llm.parse_json(r.text)
            t = d.get("type") if d.get("type") in TYPES else "other"
            ex = d.get("explanation", "")
        except ValueError:
            t, ex = "other", "parse error"
        return {**{k: it[k] for k in ("qid", "config", "verdict", "sentence", "cites")}, "type": t, "explanation": ex}

    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(classify, items))
    cnt = collections.Counter(o["type"] for o in out)
    by_cfg = collections.defaultdict(collections.Counter)
    for o in out:
        by_cfg[o["config"]][o["type"]] += 1
    examples = {t: [{"sentence": o["sentence"][:300], "explanation": o["explanation"], "qid": o["qid"]}
                    for o in out if o["type"] == t][:3] for t in TYPES}
    res = {"n_flagged_total": len(items), "classifier": "gpt-5-mini (reasoning low)", "counts": dict(cnt),
           "share": {t: round(cnt[t] / len(out), 3) for t in TYPES}, "by_config": {k: dict(v) for k, v in by_cfg.items()},
           "examples": examples,
           "note": "LLM-assigned types; not human-verified. verifier_error = classifier thinks the verifier was wrong."}
    (ROOT / "results/verifier").mkdir(parents=True, exist_ok=True)
    json.dump(res, open(ROOT / "results/verifier/failure_taxonomy.json", "w"), indent=1)
    with open(ROOT / "results/verifier/failure_taxonomy_items.jsonl", "w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("n_flagged_total", "counts", "share")}, indent=1))


if __name__ == "__main__":
    main()
