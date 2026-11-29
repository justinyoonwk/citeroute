"""Summarize load test results -> results/tables/loadtest.md and results/loadtest/latency_vs_qps.png"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/loadtest"


def fbench():
    rows = []
    for f in sorted(D.glob("fbench_bm25_c*.txt"), key=lambda p: int(re.search(r"c(\d+)", p.stem).group(1))):
        t = f.read_text(errors="ignore")
        g = lambda pat: (float(m.group(1)) if (m := re.search(pat, t)) else None)  # noqa: E731
        rows.append({"clients": int(re.search(r"c(\d+)", f.stem).group(1)), "qps": g(r"actual query rate:\s+([\d.]+)"),
                     "ok": g(r"successful requests:\s+(\d+)"), "failed": g(r"failed requests:\s+(\d+)"),
                     "avg_ms": g(r"average response time:\s+([\d.]+)"), "p50_ms": g(r"(?m)^50\s+percentile:\s+([\d.]+)"),
                     "p95_ms": g(r"(?m)^95\s+percentile:\s+([\d.]+)"), "p99_ms": g(r"(?m)^99\s+percentile:\s+([\d.]+)")})
    return rows


def main():
    lines = ["Engine level (vespa-fbench inside the Vespa container, BM25 on 1.04M arXiv docs, top 10, closed loop, 30 s per step):", "",
             "| clients | QPS | p50 ms | p95 ms | p99 ms | failed |", "|---:|---:|---:|---:|---:|---:|"]
    fb = fbench()
    for r in fb:
        lines.append(f"| {r['clients']} | {r['qps']} | {r['p50_ms']} | {r['p95_ms']} | {r['p99_ms']} | {int(r['failed'] or 0)} |")
    api = {}
    for f in sorted(D.glob("*.json")):
        d = json.load(open(f))
        api[d["method"]] = d
    lines += ["", "API level (FastAPI /search, one uvicorn worker, open-loop target QPS, 30 s per step; mean stage times from the server):", "",
              "| method | target QPS | achieved QPS | p50 ms | p95 ms | p99 ms | errors | embed ms | vespa ms | rerank ms |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m, d in api.items():
        for s in d["steps"]:
            lines.append(f"| {m} | {s['target_qps']} | {s['achieved_qps']} | {s.get('p50', '-')} | {s.get('p95', '-')} | {s.get('p99', '-')} | "
                         f"{s['error_rate']:.1%} | {s.get('embed_ms_mean', '-')} | {s.get('vespa_ms_mean', '-')} | {s.get('rerank_ms_mean', '-')} |")
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/tables/loadtest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (m, d) in enumerate(api.items()):
        st = [s for s in d["steps"] if "p50" in s]
        ax[0].plot([s["achieved_qps"] for s in st], [s["p50"] for s in st], "-o", color=f"C{i}", label=f"{m} p50")
        ax[0].plot([s["achieved_qps"] for s in st], [s["p99"] for s in st], "--", color=f"C{i}", label=f"{m} p99")
    ax[0].set_yscale("log"); ax[0].set_xlabel("achieved QPS"); ax[0].set_ylabel("latency ms"); ax[0].legend(fontsize=7)
    ax[0].set_title("API /search (open loop)"); ax[0].grid(alpha=0.3)
    if fb:
        ax[1].plot([r["qps"] for r in fb], [r["p50_ms"] for r in fb], "-o", label="p50")
        ax[1].plot([r["qps"] for r in fb], [r["p99_ms"] for r in fb], "--o", label="p99")
        for r in fb:
            ax[1].annotate(f"{r['clients']}c", (r["qps"], r["p50_ms"]), fontsize=7)
        ax[1].set_xlabel("QPS"); ax[1].set_ylabel("latency ms"); ax[1].set_title("Vespa engine BM25 (vespa-fbench)")
        ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(D / "latency_vs_qps.png", dpi=120)


if __name__ == "__main__":
    main()
