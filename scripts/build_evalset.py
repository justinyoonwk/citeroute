"""Build the fixed agent eval set -> config/evalset.jsonl (committed).

- 60 LitSearch queries (quality=2 preferred), 15 per query_set; agent split follows the LitSearch
  retrieval split (30 from LitSearch dev -> agent dev, 30 from LitSearch test -> agent test), so the
  retrieval tuning on LitSearch dev never touches agent test queries.
- 48 drafted research questions (config/research_questions.csv), 12 per type, split 50/50 per type.
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rng = random.Random(0)
    qs = [json.loads(l) for l in open(ROOT / "data/processed/queries_litsearch.jsonl", encoding="utf-8")]
    gold = {}
    for line in open(ROOT / "data/processed/qrels_litsearch.tsv", encoding="utf-8"):
        q, d, _ = line.split("\t")
        gold.setdefault(q, []).append(d)
    items = []
    for split in ("dev", "test"):
        for qset in ("inline_acl", "inline_nonacl", "manual_acl", "manual_iclr"):
            pool = [q for q in qs if q["split"] == split and q["meta"]["query_set"] == qset]
            pool.sort(key=lambda q: (-q["meta"]["quality"], q["qid"]))
            hi = [q for q in pool if q["meta"]["quality"] == 2]
            rng.shuffle(hi)
            rest = [q for q in pool if q["meta"]["quality"] != 2]
            rng.shuffle(rest)
            n = 8 if qset in ("inline_nonacl", "manual_acl") else 7  # 30 per split
            for q in (hi + rest)[:n]:
                items.append({"qid": q["qid"], "question": q["text"], "type": "lookup", "origin": "litsearch",
                              "split": split, "gold_ids": gold[q["qid"]], "meta": q["meta"]})
    rows = list(csv.DictReader(open(ROOT / "config/research_questions.csv", encoding="utf-8")))
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    for t, rs in sorted(by_type.items()):
        rs = sorted(rs, key=lambda r: r["qid"])
        rng.shuffle(rs)
        for i, r in enumerate(rs):
            items.append({"qid": r["qid"], "question": r["question"], "type": t, "origin": "drafted",
                          "split": "dev" if i < len(rs) // 2 else "test", "gold_ids": [], "meta": {}})
    with open(ROOT / "config/evalset.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(items), Counter((i["split"], i["type"]) for i in items))


if __name__ == "__main__":
    main()
