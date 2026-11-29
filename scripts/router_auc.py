"""How predictable is per-query success from query features? Held-out AUC of P(pass) per config (bar 4, judge only)."""
import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from citeroute.router.router import Router, handcrafted  # noqa: E402
from citeroute.search.embed import embed_queries  # noqa: E402
from run_router import load_grid  # noqa: E402

rows, configs, qids = load_grid(0.30 / 3600)
Q = np.array([[rows[q][c]["q"] for c in configs] for q in qids])
PS = (Q >= 4).astype(float)
qs = [rows[q]["question"] for q in qids]
types = [rows[q]["type"] for q in qids]
E, H = embed_queries(qs), np.array([handcrafted(x) for x in qs])
out = {}
for j, c in enumerate(configs):
    if PS[:, j].min() == PS[:, j].max():
        continue
    aucs, aucs_type = [], []
    for s in range(5):
        rng = random.Random(s)
        idx = list(range(len(qids)))
        rng.shuffle(idx)
        tr, te = np.array(idx[:54]), np.array(idx[54:])
        if PS[tr, j].min() == PS[tr, j].max() or PS[te, j].min() == PS[te, j].max():
            continue
        r = Router(configs, 0.5, seed=s).fit(E[tr], H[tr], PS[tr], Q[tr] * 0)
        aucs.append(roc_auc_score(PS[te, j], r.p_pass(E[te], H[te])[:, j]))
        # type-only predictor: training pass rate of the question type
        rate = {t: PS[[i for i in tr if types[i] == t], j].mean() for t in set(types)}
        aucs_type.append(roc_auc_score(PS[te, j], [rate[types[i]] for i in te]))
    if aucs:
        out[c] = {"pass_rate": round(float(PS[:, j].mean()), 3), "auc_router_features": round(float(np.mean(aucs)), 3),
                  "auc_type_only": round(float(np.mean(aucs_type)), 3), "n_splits": len(aucs)}
json.dump(out, open(ROOT / "results/router/pass_predictability.json", "w"), indent=1)
for c, v in sorted(out.items(), key=lambda kv: kv[1]["pass_rate"]):
    print(f"{c:22s} pass {v['pass_rate']:.2f}  AUC features {v['auc_router_features']:.3f}  AUC type-only {v['auc_type_only']:.3f}")
