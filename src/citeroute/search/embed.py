"""Batch-embed a processed docs file with bge-small on GPU.

python -m citeroute.search.embed litsearch [--model BAAI/bge-small-en-v1.5]
-> data/emb/<source>.npy (float16, L2-normalized, row i = line i of docs_<source>.jsonl)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[3]
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_model = {}


def doc_text(d: dict) -> str:
    return f"{d['title']}. {d['abstract']}".strip()


def get_model(name="BAAI/bge-small-en-v1.5", device=None):
    if name not in _model:
        m = SentenceTransformer(name, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if m.device.type == "cuda":
            m.half()
        m.max_seq_length = 256
        _model[name] = m
    return _model[name]


def embed_queries(texts, name="BAAI/bge-small-en-v1.5"):
    m = get_model(name)
    return m.encode([QUERY_PREFIX + t for t in texts], batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    src = ROOT / f"data/processed/docs_{a.source}.jsonl"
    out = ROOT / f"data/emb/{a.source}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    texts = [doc_text(json.loads(l)) for l in open(src, encoding="utf-8")]
    # sort by length so batches have similar padding (big speedup), then restore order
    order = np.argsort([len(t) for t in texts])
    m = get_model(a.model)
    t0 = time.time()
    embs = np.zeros((len(texts), m.get_sentence_embedding_dimension()), dtype=np.float16)
    chunk = 50_000
    for s in range(0, len(texts), chunk):
        idx = order[s:s + chunk]
        e = m.encode([texts[i] for i in idx], batch_size=a.batch, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False)
        embs[idx] = e.astype(np.float16)
        done = min(s + chunk, len(texts))
        el = time.time() - t0
        print(f"{a.source}: {done}/{len(texts)} docs, {done / el:.0f} docs/s, eta {(len(texts) - done) / (done / el):.0f}s",
              flush=True)
    np.save(out, embs)
    print("saved", out, embs.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
