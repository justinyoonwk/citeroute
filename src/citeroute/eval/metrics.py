"""Retrieval metrics (own implementation, checked against pytrec_eval in tests).

run:   {qid: [doc_id, ...]}  ranked list
qrels: {qid: {doc_id: rel}}  rel > 0 is relevant (graded rel used for nDCG gain)
"""
from __future__ import annotations

import math
import random
import statistics as st


def ndcg_at_k(ranked, rels, k=10):
    dcg = sum((2 ** rels.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted((r for r in rels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, rels, k=100):
    pos = {d for d, r in rels.items() if r > 0}
    return len(pos & set(ranked[:k])) / len(pos) if pos else 0.0


def mrr_at_k(ranked, rels, k=10):
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(run: dict, qrels: dict, ks=(10, 100)) -> dict:
    per_q = {}
    for q, rels in qrels.items():
        ranked = run.get(q, [])
        per_q[q] = {"ndcg@10": ndcg_at_k(ranked, rels, 10), "recall@100": recall_at_k(ranked, rels, 100),
                    "recall@20": recall_at_k(ranked, rels, 20), "mrr@10": mrr_at_k(ranked, rels, 10)}
    keys = next(iter(per_q.values())).keys()
    return {"n": len(per_q), **{k: st.mean(v[k] for v in per_q.values()) for k in keys}, "per_query": per_q}


def bootstrap_ci(values, iters=2000, seed=0, alpha=0.05):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(st.mean(rng.choices(values, k=n)) for _ in range(iters))
    return means[int(alpha / 2 * iters)], means[int((1 - alpha / 2) * iters) - 1]


def paired_bootstrap_p(a, b, iters=5000, seed=0):
    """Two-sided paired bootstrap p-value for mean(a) - mean(b) != 0."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    obs = st.mean(d)
    centered = [x - obs for x in d]
    n = len(d)
    hits = sum(abs(st.mean(rng.choices(centered, k=n))) >= abs(obs) for _ in range(iters))
    return (hits + 1) / (iters + 1)
