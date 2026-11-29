"""Write Vespa feed JSONL for a source (docs + embeddings) and stream it into vespa-feed-client.

python -m citeroute.search.feed litsearch            # feed via `docker exec -i vespa vespa-feed-client --stdin`
python -m citeroute.search.feed litsearch --dry-run  # print 1 op
Embedding cells are sent as a hex string of bfloat16 values (4 hex chars per cell) to keep the feed small.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def bf16_hex(v: np.ndarray) -> str:
    u = v.astype(np.float32).view(np.uint32)
    # round-to-nearest-even into the top 16 bits
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(">u2").tobytes().hex().upper()


def doc_ops(source: str, limit: int | None = None):
    embs = np.load(ROOT / f"data/emb/{source}.npy", mmap_mode="r")
    with open(ROOT / f"data/processed/docs_{source}.jsonl", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            d = json.loads(line)
            yield {"put": f"id:papers:paper::{d['id']}",
                   "fields": {"id": d["id"], "source": d["source"], "title": d["title"], "abstract": d["abstract"],
                              "authors": d["authors"], "year": d["year"], "categories": d["categories"],
                              "embedding": {"values": bf16_hex(np.asarray(embs[i]))}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps(next(doc_ops(a.source, 1)))[:600])
        return
    t0 = time.time()
    p = subprocess.Popen(["docker", "exec", "-i", "vespa", "vespa-feed-client", "--stdin",
                          "--endpoint", "http://localhost:8080/", "--connections", "4", "--show-errors"],
                         stdin=subprocess.PIPE, stdout=sys.stdout, stderr=sys.stderr)
    n = 0
    for op in doc_ops(a.source, a.limit):
        p.stdin.write((json.dumps(op, ensure_ascii=False) + "\n").encode("utf-8"))
        n += 1
    p.stdin.close()
    rc = p.wait()
    print(f"fed {n} docs from {a.source} in {time.time() - t0:.0f}s rc={rc}", flush=True)


if __name__ == "__main__":
    main()
