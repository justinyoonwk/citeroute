"""Open-loop load test of the search API (no LLM calls). Steps QPS up and records latency/error per step.

python scripts/loadtest.py --url http://127.0.0.1:8090 --methods bm25 hybrid_linear hybrid_rerank --qps 5 10 20 40 80 --duration 30
Requests are fired on a fixed schedule (open loop), so queueing shows up as latency instead of being hidden
by a closed-loop client. Stage timings (embed / vespa / rerank) come from the API response.
Output: results/loadtest/<method>.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics as st
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def queries():
    qs = [json.loads(l)["text"] for l in open(ROOT / "data/processed/queries_litsearch.jsonl", encoding="utf-8")]
    qs += [json.loads(l)["question"] for l in open(ROOT / "config/evalset.jsonl", encoding="utf-8")]
    random.Random(0).shuffle(qs)
    return qs


async def step(client, url, method, qps, duration, qs, timeout):
    lat, stages, errors, codes = [], [], 0, {}
    n = int(qps * duration)
    t_start = time.perf_counter()

    async def one(i):
        nonlocal errors
        await asyncio.sleep(max(0.0, t_start + i / qps - time.perf_counter()))
        t0 = time.perf_counter()
        try:
            r = await client.get(f"{url}/search", params={"q": qs[i % len(qs)], "method": method, "k": 10},
                                 timeout=timeout)
            dt = time.perf_counter() - t0
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            if r.status_code == 200:
                lat.append(dt * 1000)
                stages.append(r.json()["timing_ms"])
            else:
                errors += 1
        except Exception as e:
            errors += 1
            codes[type(e).__name__] = codes.get(type(e).__name__, 0) + 1

    await asyncio.gather(*(one(i) for i in range(n)))
    wall = time.perf_counter() - t_start
    res = {"target_qps": qps, "sent": n, "achieved_qps": round(len(lat) / wall, 2), "error_rate": round(errors / n, 4),
           "codes": {str(k): v for k, v in codes.items()}}
    if lat:
        res.update({f"p{p}": round(float(np.percentile(lat, p)), 1) for p in (50, 95, 99)})
        for s in ("embed_ms", "vespa_ms", "rerank_ms"):
            res[s + "_mean"] = round(st.mean(x[s] for x in stages), 2)
        res["server_total_ms_mean"] = round(st.mean(x["total_ms"] for x in stages), 2)
    return res


async def main_async(a):
    qs = queries()
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    async with httpx.AsyncClient(limits=limits) as client:
        for _ in range(20):  # warm-up
            await client.get(f"{a.url}/search", params={"q": qs[0], "method": "hybrid_rerank"}, timeout=30)
        out_dir = ROOT / "results/loadtest"
        out_dir.mkdir(parents=True, exist_ok=True)
        for m in a.methods:
            steps = []
            for q in a.qps:
                r = await step(client, a.url, m, q, a.duration, qs, a.timeout)
                steps.append(r)
                print(m, json.dumps(r), flush=True)
                if r["error_rate"] > 0.5 or r.get("p50", 0) > 10 * 1000:
                    print(m, "saturated, stopping steps", flush=True)
                    break
                await asyncio.sleep(3)
            json.dump({"method": m, "duration_s": a.duration, "steps": steps, "date": time.strftime("%Y-%m-%d %H:%M"),
                       "note": a.note}, open(out_dir / f"{m}{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--methods", nargs="+", default=["bm25", "hybrid_linear", "hybrid_rerank"])
    ap.add_argument("--qps", nargs="+", type=float, default=[5, 10, 20, 40, 80, 160])
    ap.add_argument("--duration", type=float, default=30)
    ap.add_argument("--timeout", type=float, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--note", default="")
    asyncio.run(main_async(ap.parse_args()))
