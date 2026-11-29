"""Run the research agent over the eval set for one or more configs, then judge the answers.

python scripts/run_agent.py --model claude-haiku-5-5 --method hybrid_rrf --split dev [--limit 10] [--judge]
Writes runs/agent/<config>.jsonl (one line per question; resumable: finished qids are skipped).
config name = <method>__<model>[__verify]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citeroute import llm  # noqa: E402
from citeroute.agent.agent import ResearchAgent  # noqa: E402
from citeroute.eval import judge as J  # noqa: E402
from citeroute.search.client import Searcher  # noqa: E402

RUNS = ROOT / "runs/agent"


def load_evalset(split=None, limit=None, types=None):
    items = [json.loads(l) for l in open(ROOT / "config/evalset.jsonl", encoding="utf-8")]
    if split and split != "all":
        items = [i for i in items if i["split"] == split]
    if types:
        items = [i for i in items if i["type"] in types]
    return items[:limit] if limit else items


def config_name(method, model, verify=None):
    return f"{method}__{model.replace('/', '_')}" + (f"__verify-{verify}" if verify else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--method", default="hybrid_rrf")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--judge", action="store_true", help="also run the primary judge")
    ap.add_argument("--judge2", action="store_true", help="also run the second judge")
    ap.add_argument("--tag", default="p2.agent")
    a = ap.parse_args()
    items = load_evalset(a.split, a.limit)
    RUNS.mkdir(parents=True, exist_ok=True)
    name = config_name(a.method, a.model)
    out = RUNS / f"{name}.jsonl"
    done = {}
    if out.exists():
        for line in open(out, encoding="utf-8"):
            r = json.loads(line)
            done[r["qid"]] = r
    searcher = Searcher(reranker_name="BAAI/bge-reranker-v2-m3" if False else "BAAI/bge-reranker-base")
    agent = ResearchAgent(searcher, a.model, a.method, tag=a.tag)
    lock = threading.Lock()
    spent0 = llm.spent_usd()

    def work(it):
        r = done.get(it["qid"])
        if r is None or r.get("error"):
            res = agent.run(it["question"])
            r = {"qid": it["qid"], "config": name, "method": a.method, "model": a.model, "type": it["type"],
                 "split": it["split"], "gold_ids": it["gold_ids"], **res.to_dict()}
        if a.judge and (r.get("judge") or {}).get("overall") is None and not r.get("error"):
            r["judge"] = J.judge(r["question"], r["answer"], r["passages"], J.PRIMARY, tag=a.tag.split(".")[0] + ".judge")
        if a.judge2 and (r.get("judge2") or {}).get("overall") is None and not r.get("error"):
            r["judge2"] = J.judge(r["question"], r["answer"], r["passages"], J.SECOND, tag=a.tag.split(".")[0] + ".judge2")
        with lock:
            done[it["qid"]] = r
        return r

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(work, items)):
            if (i + 1) % 10 == 0:
                print(f"{name}: {i + 1}/{len(items)} done, {time.time() - t0:.0f}s, spent ${llm.spent_usd() - spent0:.4f}",
                      flush=True)
    with open(out, "w", encoding="utf-8") as f:
        for qid in sorted(done):
            f.write(json.dumps(done[qid], ensure_ascii=False) + "\n")
    rs = [done[i["qid"]] for i in items]
    errs = sum(1 for r in rs if r.get("error"))
    cost = sum(r["cost_usd"] for r in rs)
    js = [r["judge"]["overall"] for r in rs if r.get("judge") and r["judge"]["overall"] is not None]
    print(f"{name}: n={len(rs)} errors={errs} agent_cost_logged=${cost:.4f} "
          f"judge_overall_mean={sum(js) / len(js) if js else float('nan'):.3f} (n={len(js)}) "
          f"new_spend=${llm.spent_usd() - spent0:.4f} wall={time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
