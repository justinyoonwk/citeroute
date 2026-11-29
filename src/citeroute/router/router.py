"""Cost-aware router: pick the cheapest pipeline config whose predicted quality passes a bar.

Data: one row per (query, config) with judge overall score (1-5) and cost (USD, incl. GPU-time proxy).
Model: per-config logistic regression P(pass | query features), pass = judge overall >= quality_bar.
Policy: among configs ordered by mean training cost, take the cheapest with P(pass) >= p_star;
        if none clears p_star, take the config with the highest P(pass).
Sweeping p_star traces a quality-cost curve.
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

KW_COMPARE = re.compile(r"\b(compare|compared|comparison|versus|vs\.?|differ|difference|trade-?offs?|better than)\b", re.I)
KW_RECENT = re.compile(r"\b(recent|recently|latest|since 20\d\d|20(2[3-9]))\b", re.I)
KW_MULTI = re.compile(r"\b(and how|which .* (use|used)|what .* and (what|how|which))\b", re.I)
KW_LIT = re.compile(r"^(are there|is there|can you|could you|i('m| am) looking|which paper|what paper|find)", re.I)


def handcrafted(q: str) -> list[float]:
    words = q.split()
    caps = sum(1 for w in words[1:] if w[:1].isupper() or (len(w) > 1 and w.isupper()))
    return [len(words), caps, q.count(","), float(bool(KW_COMPARE.search(q))), float(bool(KW_RECENT.search(q))),
            float(bool(KW_MULTI.search(q))), float(bool(KW_LIT.search(q))), float(q.lower().startswith("how")),
            float(q.lower().startswith("what")), float(" and " in q.lower())]


class Featurizer:
    def __init__(self, emb_dim: int = 16, seed: int = 0):
        self.emb_dim, self.seed = emb_dim, seed

    def fit(self, emb: np.ndarray, hand: np.ndarray):
        self.pca = PCA(n_components=min(self.emb_dim, len(emb) - 1), random_state=self.seed).fit(emb)
        self.sc = StandardScaler().fit(np.hstack([self.pca.transform(emb), hand]))
        return self

    def transform(self, emb, hand):
        return self.sc.transform(np.hstack([self.pca.transform(emb), hand]))


class Router:
    def __init__(self, configs: list[str], quality_bar: float = 4.0, C: float = 0.5, emb_dim: int = 16, seed: int = 0):
        self.configs, self.bar, self.C, self.emb_dim, self.seed = configs, quality_bar, C, emb_dim, seed

    def fit(self, emb, hand, quality: np.ndarray, cost: np.ndarray):
        """quality, cost: [n_queries, n_configs]"""
        self.f = Featurizer(self.emb_dim, self.seed).fit(emb, hand)
        X = self.f.transform(emb, hand)
        self.mean_cost = cost.mean(0)
        self.order = np.argsort(self.mean_cost)
        self.models = []
        for j in range(len(self.configs)):
            y = (quality[:, j] >= self.bar).astype(int)
            if y.min() == y.max():  # constant label: store the rate
                self.models.append(float(y.mean()))
            else:
                self.models.append(LogisticRegression(C=self.C, max_iter=2000).fit(X, y))
        return self

    def p_pass(self, emb, hand):
        X = self.f.transform(emb, hand)
        cols = [np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1] for m in self.models]
        return np.stack(cols, 1)

    def route(self, emb, hand, p_star: float) -> np.ndarray:
        P = self.p_pass(emb, hand)
        choice = np.empty(len(P), dtype=int)
        for i, p in enumerate(P):
            ok = [j for j in self.order if p[j] >= p_star]
            choice[i] = ok[0] if ok else int(np.argmax(p))
        return choice


def rule_based(questions, cheap: int, strong: int) -> np.ndarray:
    """Hand rule: comparison / multi-part / recency questions -> strong config, else cheap config."""
    out = []
    for q in questions:
        hard = KW_COMPARE.search(q) or KW_RECENT.search(q) or KW_MULTI.search(q) or len(q.split()) > 22
        out.append(strong if hard else cheap)
    return np.array(out)


class DeployRouter:
    """Router trained on all grid queries, used by the API (/answer with config=None)."""

    def __init__(self, router: Router, configs: list[str], p_star: float):
        self.r, self.configs, self.p = router, configs, p_star

    def choose(self, question: str) -> str:
        from ..search.embed import embed_queries
        e = embed_queries([question])
        h = np.array([handcrafted(question)])
        return self.configs[int(self.r.route(e, h, self.p)[0])]
