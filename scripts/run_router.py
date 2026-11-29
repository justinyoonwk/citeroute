"""Phase 4 router experiment: quality-cost curves on held-out queries, baselines, failure analysis.

python scripts/run_router.py [--bar 4] [--gpu-usd-per-hour 0.30]
Inputs: runs/grid/*.jsonl (one file per config). Output: results/router/*.json, results/router/pareto.png

Protocol
- quality = primary judge overall (1-5); pass = quality >= bar.
- cost    = API USD (token-based list price) + GPU seconds x GPU price (proxy for the local model + rerank + NLI).
- splits  : seed 0 = the fixed eval-set split (train on dev, test on test); seeds 1..4 = random 50/50 splits
            stratified by question type. Router hyper-parameters are fixed a priori (C=0.5, 16 PCA dims);
            p_star is swept to trace the curve (operating points, not tuned on test).
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute.router.router import Router, handcrafted, rule_based  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_grid import NLI_S_PER_CALL, gpu_seconds  # noqa: E402

P_GRID = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.01]


def load_grid(gpu_price_s):
    rows = {}
    for f in sorted((ROOT / "runs/grid").glob("*.jsonl")):
        cfg = f.stem
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error") or not r.get("judge") or r["judge"].get("overall") is None:
                continue
            # recomputed with the current accounting (local LLM share + per-search embed/rerank + NLI for verify=on)
            gpu_s = gpu_seconds(r) + (NLI_S_PER_CALL * r["verify_info"].get("verifier_calls", 0) if r.get("verify") == "on" else 0.0)
            rows.setdefault(r["qid"], {"question": r["question"], "type": r["type"], "split": r["split"]})[cfg] = {
                "q": r["judge"]["overall"], "api": r["api_cost"], "gpu_s": gpu_s,
                "cost": r["api_cost"] + gpu_s * gpu_price_s, "cp": (r.get("check") or {}).get("citation_precision"),
                "cr": (r.get("check") or {}).get("citation_recall"), "lat": r.get("wall_s")}
    configs = sorted({c for v in rows.values() for c in v if c not in ("question", "type", "split")})
    qids = [q for q, v in rows.items() if all(c in v for c in configs)]
    return rows, configs, sorted(qids)


def evaluate_choice(choice, Q, C, CP, PS):
    i = np.arange(len(choice))
    return {"quality": float(Q[i, choice].mean()), "pass": float(PS[i, choice].mean()), "cost": float(C[i, choice].mean()),
            "cit_precision": float(np.nanmean(CP[i, choice]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bar", type=float, default=4.0)
    ap.add_argument("--gpu-usd-per-hour", type=float, default=0.30)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--trust-cp", type=float, default=None,
                    help="also require ALCE citation precision >= this for a pass (verifier-measured)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    rows, configs, qids = load_grid(a.gpu_usd_per_hour / 3600)
    print(f"{len(qids)} queries with all {len(configs)} configs: {configs}")
    Q = np.array([[rows[q][c]["q"] for c in configs] for q in qids])
    C = np.array([[rows[q][c]["cost"] for c in configs] for q in qids])
    API = np.array([[rows[q][c]["api"] for c in configs] for q in qids])
    CP = np.array([[rows[q][c]["cp"] if rows[q][c]["cp"] is not None else np.nan for c in configs] for q in qids])
    PS = Q >= a.bar
    if a.trust_cp is not None:
        PS = PS & (np.nan_to_num(CP, nan=0.0) >= a.trust_cp)
    questions = [rows[q]["question"] for q in qids]
    types = [rows[q]["type"] for q in qids]
    from citeroute.search.embed import embed_queries
    E = embed_queries(questions)
    H = np.array([handcrafted(x) for x in questions])

    # per-config table (all queries)
    cfg_table = {c: {"quality": float(Q[:, j].mean()), "pass": float(PS[:, j].mean()), "cost": float(C[:, j].mean()),
                     "api_cost": float(API[:, j].mean()), "cit_precision": float(np.nanmean(CP[:, j]))}
                 for j, c in enumerate(configs)}

    def splits():
        idx = np.arange(len(qids))
        yield 0, [i for i in idx if rows[qids[i]]["split"] == "dev"], [i for i in idx if rows[qids[i]]["split"] == "test"]
        for s in range(1, a.seeds):
            rng = random.Random(s)
            tr, te = [], []
            for t in sorted(set(types)):
                g = [i for i in idx if types[i] == t]
                rng.shuffle(g)
                tr += g[:len(g) // 2]
                te += g[len(g) // 2:]
            yield s, tr, te

    per_seed = []
    for seed, tr, te in splits():
        tr, te = np.array(tr), np.array(te)
        res = {"seed": seed, "n_train": len(tr), "n_test": len(te), "router": [], "baselines": {}}
        rt = Router(configs, 0.5, seed=seed).fit(E[tr], H[tr], PS[tr].astype(float), C[tr])
        for p in P_GRID:
            ch = rt.route(E[te], H[te], p)
            res["router"].append({"p_star": p, **evaluate_choice(ch, Q[te], C[te], CP[te], PS[te]),
                                  "config_share": {configs[j]: float((ch == j).mean()) for j in set(ch.tolist())}})
        mq = Q[tr].mean(0)
        mc = C[tr].mean(0)
        best = int(np.argmax(mq))
        cheapest = int(np.argmin(mc))
        priciest = int(np.argmax(mc))
        passr = PS[tr].mean(0)
        best_pass = int(np.argmax(passr + 1e-6 * mq))
        ok = [j for j in np.argsort(mc) if passr[j] >= 0.8]
        cheap_ok = int(ok[0]) if ok else best
        n = len(te)
        res["baselines"]["always_best_quality(" + configs[best] + ")"] = evaluate_choice(np.full(n, best), Q[te], C[te], CP[te], PS[te])
        res["baselines"]["always_most_expensive(" + configs[priciest] + ")"] = evaluate_choice(np.full(n, priciest), Q[te], C[te], CP[te], PS[te])
        res["baselines"]["always_cheapest(" + configs[cheapest] + ")"] = evaluate_choice(np.full(n, cheapest), Q[te], C[te], CP[te], PS[te])
        rng = np.random.default_rng(seed)
        rnd = [evaluate_choice(rng.integers(0, len(configs), n), Q[te], C[te], CP[te], PS[te]) for _ in range(200)]
        res["baselines"]["random"] = {k: float(np.mean([r[k] for r in rnd])) for k in rnd[0]}
        res["baselines"]["always_best_pass(" + configs[best_pass] + ")"] = evaluate_choice(np.full(n, best_pass), Q[te], C[te], CP[te], PS[te])
        res["baselines"][f"rule(cheap={configs[cheap_ok]},strong={configs[best_pass]})"] = evaluate_choice(
            rule_based([questions[i] for i in te], cheap_ok, best_pass), Q[te], C[te], CP[te], PS[te])
        orc = []
        for i in te:
            passing = [j for j in np.argsort(C[i]) if PS[i, j]]
            orc.append(passing[0] if passing else int(np.argmax(Q[i])))
        res["baselines"]["oracle"] = evaluate_choice(np.array(orc), Q[te], C[te], CP[te], PS[te])
        # failure analysis at p*=0.8: test queries where the router's pick fails the bar but some config passes
        ch = rt.route(E[te], H[te], 0.8)
        fails = []
        for k, i in enumerate(te):
            if not PS[i, ch[k]] and PS[i].any():
                fails.append({"qid": qids[i], "type": types[i], "picked": configs[ch[k]], "q": float(Q[i, ch[k]]),
                              "passing_cheapest": configs[[j for j in np.argsort(C[i]) if PS[i, j]][0]]})
        res["failures_p0.8"] = fails
        per_seed.append(res)
        if seed == 0:
            final = Router(configs, 0.5, seed=0).fit(E, H, PS.astype(float), C)  # deployable router trained on all queries

    out = ROOT / ("results/router" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(per_seed, configs, types, qids)
    json.dump({"configs": cfg_table, "bar": a.bar, "trust_cp": a.trust_cp, "gpu_usd_per_hour": a.gpu_usd_per_hour, "n_queries": len(qids),
               "per_seed": per_seed, "summary": summary}, open(out / "router_results.json", "w"), indent=1)
    plot(cfg_table, summary, out / "pareto.png", a.bar)
    pickle.dump(DeployRouter(final, configs, p_star=0.8), open(out / "router.pkl", "wb"))
    print(json.dumps(summary["table"], indent=1))


class DeployRouter:
    def __init__(self, router, configs, p_star):
        self.r, self.configs, self.p = router, configs, p_star

    def choose(self, question: str) -> str:
        from citeroute.search.embed import embed_queries
        e = embed_queries([question])
        h = np.array([handcrafted(question)])
        return self.configs[int(self.r.route(e, h, self.p)[0])]


def summarize(per_seed, configs, types, qids):
    def ci(v):
        v = np.array(v)
        if len(v) < 2:
            return [float(v.mean()), float(v.mean())]
        se = v.std(ddof=1) / np.sqrt(len(v))
        return [float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se)]
    table = {}
    for k in range(len(P_GRID)):
        pts = [s["router"][k] for s in per_seed]
        table[f"router p*={P_GRID[k]}"] = {m: float(np.mean([p[m] for p in pts])) for m in ("quality", "pass", "cost", "cit_precision")}
        table[f"router p*={P_GRID[k]}"].update({m + "_ci95": ci([p[m] for p in pts]) for m in ("quality", "cost")})
    names = [b.split("(")[0] for b in per_seed[0]["baselines"]]
    for nm in names:
        pts = [next(v for k, v in s["baselines"].items() if k.split("(")[0] == nm) for s in per_seed]
        table[nm] = {m: float(np.mean([p[m] for p in pts])) for m in ("quality", "pass", "cost", "cit_precision")}
        table[nm].update({m + "_ci95": ci([p[m] for p in pts]) for m in ("quality", "cost")})
        table[nm]["chosen_seed0"] = next(k for k in per_seed[0]["baselines"] if k.split("(")[0] == nm)
    fail_types = {}
    for s in per_seed:
        for f in s["failures_p0.8"]:
            fail_types[f["type"]] = fail_types.get(f["type"], 0) + 1
    if "always_cheapest" in table and "always_best_pass" in table:
        c0, c1 = table["always_cheapest"], table["always_best_pass"]
        for k, v in table.items():
            if k.startswith("router") and c1["cost"] > c0["cost"]:
                fr = min(1.0, max(0.0, (v["cost"] - c0["cost"]) / (c1["cost"] - c0["cost"])))
                v["mix_pass_at_same_cost"] = c0["pass"] + fr * (c1["pass"] - c0["pass"])
                v["mix_quality_at_same_cost"] = c0["quality"] + fr * (c1["quality"] - c0["quality"])
    return {"table": table, "router_failures_by_type_p0.8": fail_types,
            "note": "mean over seeds; CI = mean +- 1.96 SE across seeds (5 splits)"}


def plot(cfg_table, summary, path, bar):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for j, metric in enumerate(("quality", "pass")):
        a = ax[j]
        for c, v in cfg_table.items():
            a.scatter(v["cost"] * 1000, v[metric], color="0.6", s=18)
            a.annotate(c.replace("__", "/"), (v["cost"] * 1000, v[metric]), fontsize=6, color="0.4")
        rt = [(k, v) for k, v in summary["table"].items() if k.startswith("router")]
        xs = [v["cost"] * 1000 for _, v in rt]
        ys = [v[metric] for _, v in rt]
        a.plot(xs, ys, "-o", color="C0", label="router (mean of 5 splits)", ms=4)
        if metric == "quality":
            lo = [v["quality_ci95"][0] for _, v in rt]
            hi = [v["quality_ci95"][1] for _, v in rt]
            a.fill_between(xs, lo, hi, color="C0", alpha=0.15)
        for i, nm in enumerate(("always_best_quality", "always_best_pass", "always_most_expensive", "always_cheapest", "random", "rule", "oracle")):
            if nm in summary["table"]:
                v = summary["table"][nm]
                a.scatter(v["cost"] * 1000, v[metric], marker="*" if nm == "oracle" else "s", s=60, color=f"C{i + 1}", label=nm)
        # cost-matched random mixture of the cheapest and the best-pass fixed configs (what a router must beat)
        if "always_cheapest" in summary["table"] and "always_best_pass" in summary["table"]:
            c0, c1 = summary["table"]["always_cheapest"], summary["table"]["always_best_pass"]
            f = np.linspace(0, 1, 50)  # mixing is linear in cost, so draw it densely on the log axis
            a.plot((c0["cost"] + f * (c1["cost"] - c0["cost"])) * 1000, c0[metric] + f * (c1[metric] - c0[metric]), "--",
                   color="0.3", lw=1, label="random mix cheapest/best-pass")
        a.set_xscale("symlog", linthresh=0.1)
        a.set_xlabel("cost per query (USD x 1e-3, API + GPU proxy)")
        a.set_ylabel("judge overall (1-5)" if metric == "quality" else f"pass rate (overall >= {bar})")
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Held-out quality vs cost (grey: fixed configs on all queries)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
