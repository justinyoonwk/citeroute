"""Summaries of the Phase 4 grid -> results/grid_summary.json, results/tables/grid.md, results/tables/verifier_loop.md

- per config: judge overall (CI), pass rate, ALCE citation precision / recall, API $/query, GPU s/query, latency
- verifier loop effect (Phase 3): for each (retrieval, llm), on minus off for the same queries, with paired bootstrap p
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from citeroute.eval.metrics import bootstrap_ci, paired_bootstrap_p  # noqa: E402
from run_grid import NLI_S_PER_CALL, gpu_seconds  # noqa: E402

GPU_USD_PER_H = 0.30


def load():
    out = {}
    for f in sorted((ROOT / "runs/grid").glob("*.jsonl")):
        rows = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("error") or not r.get("judge") or r["judge"].get("overall") is None:
                continue
            r["gpu_s2"] = gpu_seconds(r) + (NLI_S_PER_CALL * r["verify_info"].get("verifier_calls", 0)
                                            if r.get("verify") == "on" else 0.0)
            rows[r["qid"]] = r
        out[f.stem] = rows
    return out


def main():
    g = load()
    common = set.intersection(*(set(v) for v in g.values())) if g else set()
    summ = {}
    for cfg, rows in g.items():
        rs = [rows[q] for q in sorted(common)]
        if not rs:
            continue
        q = [r["judge"]["overall"] for r in rs]
        summ[cfg] = {"n": len(rs), "judge_overall": round(st.mean(q), 3), "judge_ci95": [round(x, 3) for x in bootstrap_ci(q)],
                     "pass@4": round(sum(x >= 4 for x in q) / len(q), 3),
                     "groundedness": round(st.mean(r["judge"]["groundedness"] for r in rs), 3),
                     "completeness": round(st.mean(r["judge"]["completeness"] for r in rs), 3),
                     "cit_precision": round(st.mean(r["check"]["citation_precision"] for r in rs), 3),
                     "cit_recall": round(st.mean(r["check"]["citation_recall"] for r in rs), 3),
                     "api_usd": round(st.mean(r["api_cost"] for r in rs), 5),
                     "gpu_s": round(st.mean(r["gpu_s2"] for r in rs), 2),
                     "total_usd": round(st.mean(r["api_cost"] + r["gpu_s2"] * GPU_USD_PER_H / 3600 for r in rs), 5),
                     # latency only from rows whose LLM calls were all real (cache hits have ~0 latency);
                     # measured with 12 concurrent workers, so it is indicative, not a serving SLO
                     "latency_s_p50": (round(st.median(lat), 1) if (lat := [r.get("wall_s", r["total_s"]) for r in rs
                                       if not any(c.get("cached") for c in r.get("calls", []))]) else None),
                     "latency_n": len(lat)}
    loop = {}
    for cfg in g:
        if not cfg.endswith("__off") or cfg.replace("__off", "__on") not in g:
            continue
        on, off = g[cfg.replace("__off", "__on")], g[cfg]
        qs = sorted(set(on) & set(off))
        d = {}
        for k, f in (("judge_overall", lambda r: r["judge"]["overall"]), ("cit_precision", lambda r: r["check"]["citation_precision"]),
                     ("cit_recall", lambda r: r["check"]["citation_recall"]), ("completeness", lambda r: r["judge"]["completeness"]),
                     ("groundedness", lambda r: r["judge"]["groundedness"]), ("n_sentences", lambda r: r["check"]["n_sentences"])):
            a, b = [f(on[q]) for q in qs], [f(off[q]) for q in qs]
            d[k] = {"off": round(st.mean(b), 3), "on": round(st.mean(a), 3), "delta": round(st.mean(a) - st.mean(b), 3),
                    "p": round(paired_bootstrap_p(a, b), 4)}
        d["extra_api_usd"] = round(st.mean(on[q]["api_cost"] - off[q]["api_cost"] for q in qs), 5)
        d["regenerated_frac"] = round(st.mean(on[q]["verify_info"]["regenerated"] for q in qs), 3)
        d["verifier_llm_frac"] = round(sum(on[q]["verify_info"]["verifier_llm_calls"] for q in qs) /
                                       max(1, sum(on[q]["verify_info"]["verifier_calls"] for q in qs)), 3)
        d["n"] = len(qs)
        loop[cfg.replace("__off", "")] = d
    json.dump({"configs": summ, "verifier_loop": loop, "n_common_queries": len(common), "gpu_usd_per_hour": GPU_USD_PER_H},
              open(ROOT / "results/grid_summary.json", "w"), indent=1)
    lines = [f"Queries: {len(common)} (all configs answered and judged). Judge: gpt-5-mini. Citation P/R: ALCE-style, cascade verifier.",
             f"total $ = API list price + GPU seconds x ${GPU_USD_PER_H}/h (RTX 3090 rental proxy).", "",
             "| config | judge overall [95% CI] | pass@4 | cit. precision | cit. recall | API $/q | GPU s/q | total $/q | p50 latency s (n uncached) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for cfg, v in sorted(summ.items(), key=lambda kv: kv[1]["total_usd"]):
        lines.append(f"| {cfg} | {v['judge_overall']} [{v['judge_ci95'][0]}, {v['judge_ci95'][1]}] | {v['pass@4']} | {v['cit_precision']} | "
                     f"{v['cit_recall']} | {v['api_usd']:.5f} | {v['gpu_s']} | {v['total_usd']:.5f} | {v['latency_s_p50']} ({v['latency_n']}) |")
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/grid.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    l2 = ["| retrieval / llm | judge off -> on (p) | completeness off -> on | cit. precision off -> on (p) | cit. recall off -> on (p) | sentences off -> on | extra API $/q | regenerated | verifier LLM share |",
          "|---|---|---|---|---|---|---:|---:|---:|"]
    for k, d in sorted(loop.items()):
        l2.append(f"| {k} | {d['judge_overall']['off']} -> {d['judge_overall']['on']} ({d['judge_overall']['p']}) | "
                  f"{d['completeness']['off']} -> {d['completeness']['on']} | "
                  f"{d['cit_precision']['off']} -> {d['cit_precision']['on']} ({d['cit_precision']['p']}) | "
                  f"{d['cit_recall']['off']} -> {d['cit_recall']['on']} ({d['cit_recall']['p']}) | "
                  f"{d['n_sentences']['off']} -> {d['n_sentences']['on']} | {d['extra_api_usd']:.5f} | {d['regenerated_frac']} | {d['verifier_llm_frac']} |")
    (ROOT / "results/tables/verifier_loop.md").write_text("\n".join(l2) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print()
    print("\n".join(l2))


if __name__ == "__main__" and "--strategy" not in sys.argv:
    main()


def strategy_table():
    """Phase 3: verifier-loop strategy ablation (delete vs research) on the same (retrieval, llm)."""
    g = load()
    rows = []
    for f in sorted((ROOT / "runs/grid_delete").glob("*.jsonl")):
        base = f.stem.replace("__on-delete", "")
        dele = {}
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if not r.get("error") and r.get("judge") and r["judge"].get("overall") is not None:
                dele[r["qid"]] = r
        off, res = g.get(base + "__off", {}), g.get(base + "__on", {})
        qs = sorted(set(dele) & set(off) & set(res))
        if not qs:
            continue
        for name, src in (("off", off), ("delete", dele), ("research", res)):
            rows.append({"config": base, "strategy": name, "n": len(qs),
                         "judge": round(st.mean(src[q]["judge"]["overall"] for q in qs), 3),
                         "completeness": round(st.mean(src[q]["judge"]["completeness"] for q in qs), 3),
                         "cit_precision": round(st.mean(src[q]["check"]["citation_precision"] for q in qs), 3),
                         "cit_recall": round(st.mean(src[q]["check"]["citation_recall"] for q in qs), 3),
                         "sentences": round(st.mean(src[q]["check"]["n_sentences"] for q in qs), 2),
                         "api_usd": round(st.mean(src[q]["api_cost"] for q in qs), 5)})
    lines = ["| config | strategy | n | judge | completeness | cit. precision | cit. recall | sentences | API $/q |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['config']} | {r['strategy']} | {r['n']} | {r['judge']} | {r['completeness']} | {r['cit_precision']} | "
              f"{r['cit_recall']} | {r['sentences']} | {r['api_usd']:.5f} |" for r in rows]
    (ROOT / "results/tables/verifier_strategy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(rows, open(ROOT / "results/verifier/strategy_ablation.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__" and "--strategy" in sys.argv:
    strategy_table()
