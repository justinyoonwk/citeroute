"""Incremental indexing: fetch new arXiv cs.* papers from the arXiv API, embed, and feed into the live
Vespa index with /document/v1 PUTs (no re-index, no redeploy). Measures feed-to-searchable latency.

python scripts/incremental_index.py --max 300            # one run (meant to be scheduled, e.g. hourly)
State (last seen submission time) is kept in data/incremental_state.json; runs are logged to
results/incremental/runs.jsonl. arXiv API etiquette: 3 s between requests, generic User-Agent.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute.search.embed import doc_text, get_model  # noqa: E402
from citeroute.search.feed import bf16_hex  # noqa: E402

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
VESPA_DOC = "http://127.0.0.1:8080/document/v1/papers/paper/docid/"
VESPA_SEARCH = "http://127.0.0.1:8080/search/"
STATE = ROOT / "data/incremental_state.json"
UA = {"User-Agent": "citeroute-research-prototype/0.1"}


def fetch(max_n, page=100):
    out = []
    for start in range(0, max_n, page):
        r = requests.get(API, params={"search_query": "cat:cs.*", "sortBy": "submittedDate", "sortOrder": "descending",
                                      "start": start, "max_results": min(page, max_n - start)}, headers=UA, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        for e in root.findall("a:entry", NS):
            aid = e.find("a:id", NS).text.rsplit("/abs/", 1)[1]
            aid = re.sub(r"v\d+$", "", aid)
            pub = e.find("a:published", NS).text
            out.append({"id": f"ax:{aid}", "source": "arxiv",
                        "title": " ".join(e.find("a:title", NS).text.split()),
                        "abstract": " ".join(e.find("a:summary", NS).text.split()),
                        "authors": [a.find("a:name", NS).text for a in e.findall("a:author", NS)][:20],
                        "year": int(pub[:4]), "published": pub,
                        "categories": [c.get("term") for c in e.findall("a:category", NS)]})
        time.sleep(3)
    return out


def exists(doc_id):
    r = requests.get(VESPA_DOC + doc_id, timeout=10)
    return r.status_code == 200


def searchable(doc_id, title):
    body = {"yql": f'select id from paper where id contains "{doc_id}"', "hits": 1}
    r = requests.post(VESPA_SEARCH, json=body, timeout=10)
    return r.json()["root"]["fields"]["totalCount"] > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=300)
    a = ap.parse_args()
    t0 = time.time()
    state = json.loads(STATE.read_text()) if STATE.exists() else {"last_published": "2026-10-27T00:00:00Z"}
    papers = fetch(a.max)
    t_fetch = time.time() - t0
    new = [p for p in papers if p["published"] > state["last_published"] and not exists(p["id"])]
    m = get_model()
    t1 = time.time()
    embs = m.encode([doc_text(p) for p in new], batch_size=64, normalize_embeddings=True) if new else []
    t_embed = time.time() - t1
    s = requests.Session()
    lat = []
    t2 = time.time()
    for p, e in zip(new, embs):
        fields = {k: p[k] for k in ("id", "source", "title", "abstract", "authors", "year", "categories")}
        fields["embedding"] = {"values": bf16_hex(e)}
        tp = time.time()
        r = s.post(VESPA_DOC + p["id"], json={"fields": fields}, timeout=30)
        r.raise_for_status()
        # feed-to-searchable: poll the search API until the doc is visible
        while not searchable(p["id"], p["title"]):
            time.sleep(0.01)
            if time.time() - tp > 30:
                break
        lat.append((time.time() - tp) * 1000)
    t_feed = time.time() - t2
    if new:
        state["last_published"] = max(p["published"] for p in new)
        STATE.write_text(json.dumps(state))
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "fetched": len(papers), "new": len(new),
           "fetch_s": round(t_fetch, 1), "embed_s": round(t_embed, 2), "feed_s": round(t_feed, 2),
           "feed_to_searchable_ms_p50": round(sorted(lat)[len(lat) // 2], 1) if lat else None,
           "feed_to_searchable_ms_max": round(max(lat), 1) if lat else None,
           "newest": state["last_published"], "example": new[0]["title"] if new else None}
    out = ROOT / "results/incremental"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
