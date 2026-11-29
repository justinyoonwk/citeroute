"""Normalize raw datasets into data/processed/*.jsonl and fix dev/test splits.

Outputs
  data/processed/docs_{litsearch,scidocs,scifact,arxiv}.jsonl  {id, source, title, abstract, authors, year, categories}
  data/processed/queries_{litsearch,scidocs,scifact}.jsonl     {qid, text, split, meta}
  data/processed/qrels_{name}.tsv                              qid, doc_id, rel
  config/splits/*.json                                          fixed split membership (committed)

Doc ids are prefixed with the source ("ls:", "sd:", "sf:", "ax:") so they are unique across the index.
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW, OUT, SPLITS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "config/splits"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f￾￿]")


def clean(s):
    # Vespa rejects control code points in string fields
    return re.sub(r"\s+", " ", _CTRL.sub(" ", str(s or ""))).strip()


def split_ids(ids, frac_dev, seed, strata=None):
    """Deterministic stratified split; returns {id: 'dev'|'test'}."""
    rng = random.Random(seed)
    groups = {}
    for i, q in enumerate(ids):
        groups.setdefault(strata[i] if strata else "all", []).append(q)
    out = {}
    for g in sorted(groups):
        xs = sorted(groups[g])
        rng.shuffle(xs)
        n_dev = round(frac_dev * len(xs))
        for k, q in enumerate(xs):
            out[q] = "dev" if k < n_dev else "test"
    return out


def litsearch():
    q = pd.read_parquet(glob.glob(str(RAW / "LitSearch/query/*.parquet"))[0])
    c = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(str(RAW / "LitSearch/corpus_clean/*.parquet")))])
    docs = [{"id": f"ls:{r.corpusid}", "source": "litsearch", "title": clean(r.title), "abstract": clean(r.abstract),
             "authors": [], "year": 0, "categories": []} for r in c.itertuples()]
    write_jsonl(OUT / "docs_litsearch.jsonl", docs)
    qids = [f"ls{i:04d}" for i in range(len(q))]
    sp = split_ids(qids, 0.3, 0, strata=list(q.query_set))
    rows, qrels = [], []
    for qid, r in zip(qids, q.itertuples()):
        rows.append({"qid": qid, "text": clean(r.query), "split": sp[qid],
                     "meta": {"query_set": r.query_set, "specificity": int(r.specificity), "quality": int(r.quality)}})
        qrels += [(qid, f"ls:{d}", 1) for d in r.corpusids]
    write_jsonl(OUT / "queries_litsearch.jsonl", rows)
    pd.DataFrame(qrels).to_csv(OUT / "qrels_litsearch.tsv", sep="\t", header=False, index=False)
    json.dump(sp, open(SPLITS / "litsearch.json", "w"), indent=0)
    print("litsearch", len(docs), "docs", len(rows), "queries", len(qrels), "qrels")


def beir(name, prefix):
    c = pd.read_parquet(glob.glob(str(RAW / f"{name}/corpus/*.parquet"))[0])
    q = pd.read_parquet(glob.glob(str(RAW / f"{name}/queries/*.parquet"))[0])
    docs = [{"id": f"{prefix}:{r._1}", "source": name, "title": clean(r.title), "abstract": clean(r.text),
             "authors": [], "year": 0, "categories": []} for r in c.itertuples()]
    write_jsonl(OUT / f"docs_{name}.jsonl", docs)
    qtext = dict(zip(q["_id"].astype(str), q["text"]))
    rows, sp = [], {}
    for split_name, fname in (("test", "test.tsv"), ("dev", "train.tsv")):
        f = RAW / f"{name}-qrels/{fname}"
        if not f.exists():
            continue
        qr = pd.read_csv(f, sep="\t", dtype=str)
        qr = qr[qr["score"].astype(int) > 0]
        out = [(r["query-id"], f"{prefix}:{r['corpus-id']}", int(r["score"])) for _, r in qr.iterrows()]
        pd.DataFrame(out).to_csv(OUT / f"qrels_{name}_{split_name}.tsv", sep="\t", header=False, index=False)
        for qid in sorted(set(qr["query-id"])):
            sp[qid] = split_name
            rows.append({"qid": qid, "text": clean(qtext[qid]), "split": split_name, "meta": {}})
    write_jsonl(OUT / f"queries_{name}.jsonl", rows)
    json.dump(sp, open(SPLITS / f"{name}.json", "w"), indent=0)
    print(name, len(docs), "docs", {s: sum(v == s for v in sp.values()) for s in ("dev", "test")})


def arxiv(min_year: int = 0):
    """All papers with at least one cs.* category. Streams the 11 parquet shards."""
    files = sorted(glob.glob(str(RAW / "arxiv/data/*.parquet")))
    n = 0
    with open(OUT / "docs_arxiv.jsonl", "w", encoding="utf-8") as f:
        for p in files:
            df = pd.read_parquet(p, columns=["id", "title", "abstract", "authors", "categories", "update_date", "versions"])
            cs = df[df["categories"].str.contains(r"(?:^|\s)cs\.", regex=True)]
            for r in cs.itertuples():
                year = _first_version_year(r.versions) or int(str(r.update_date)[:4])
                if year < min_year:
                    continue
                authors = [a.strip() for a in re.split(r",| and ", clean(r.authors)) if a.strip()][:20]
                f.write(json.dumps({"id": f"ax:{r.id}", "source": "arxiv", "title": clean(r.title),
                                    "abstract": clean(r.abstract), "authors": authors, "year": year,
                                    "categories": r.categories.split()}, ensure_ascii=False) + "\n")
                n += 1
            print(os.path.basename(p), "cumulative cs docs", n, flush=True)
    print("arxiv", n)


_MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}


def _first_version_year(versions):
    # `versions` is a string like "[{'version': 'v1', 'created': 'Mon, 7 Dec 1998 ...'} ...]";
    # the first 4-digit year in it is the v1 submission year
    m = re.search(r"\b(19|20)\d{2}\b", str(versions))
    return int(m.group(0)) if m else None


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1:] or ["litsearch", "scidocs", "scifact"]
    if "litsearch" in what:
        litsearch()
    if "scidocs" in what:
        beir("scidocs", "sd")
    if "scifact" in what:
        beir("scifact", "sf")
    if "arxiv" in what:
        arxiv()
