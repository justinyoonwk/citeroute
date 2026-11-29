"""Phase 4: run every pipeline config on the eval set and record quality + cost.

Config space: retrieval {bm25, hybrid, rerank} x llm {local, haiku, flash} x verifier {off, on}.
- verifier=on reuses the verifier=off run of the same (retrieval, llm) as its first draft and then runs the
  verifier loop (cascade NLI -> gemini-2.5-flash-lite, strategy 'research'); so its cost = draft + loop.
- every answer is judged by the primary judge (gpt-5-mini) and checked by the citation checker (ALCE-style
  recall/precision with the same cascade verifier), so quality is measured the same way for all configs.
- API cost is recomputed from token counts x list price (cache hits do not hide cost).

python scripts/run_grid.py --llms haiku --retrievals bm25 hybrid rerank --split all [--limit 10]
Output: runs/grid/<retrieval>__<llm>__<verify>.jsonl (resumable)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from citeroute import llm  # noqa: E402
from citeroute.agent.agent import AgentResult, ResearchAgent  # noqa: E402
from citeroute.agent.verified import run_verified  # noqa: E402
from citeroute.eval import judge as J  # noqa: E402
from citeroute.search.client import Searcher  # noqa: E402
from citeroute.verify.citations import CitationChecker  # noqa: E402
from citeroute.verify.verifier import CascadeVerifier, LLMVerifier, NLIVerifier  # noqa: E402
from run_agent import load_evalset  # noqa: E402

LLMS = {"local": "local/qwen2.5-7b", "haiku": "claude-haiku-5-5", "flash": "gemini-2.5-flash",
        "sonnet": "claude-sonnet-5-5"}
RETR = {"bm25": "bm25", "hybrid": "hybrid_linear", "rerank": "hybrid_rerank"}
OUT = ROOT / "runs/grid"
_nli_lock = threading.Lock()


class LockedNLI:
    """NLI model shared across threads."""

    def __init__(self, nli):
        self.nli = nli
        self.name = nli.name

    def verify_many(self, pairs):
        with _nli_lock:
            return self.nli.verify_many(pairs)


NLI_S_PER_CALL = 0.0172  # DeBERTa-v3-large fp16: 17.2 ms/pair on SciFact dev (results/verifier/scifact_dev_*.json, nli.ms_per_pair)


# per-search GPU cost measured on an idle GPU (results/retrieval/litsearch_test.json, mean stage times):
# query embedding mean 10 ms (hybrid_linear 11.3, hybrid_rerank 9.6); cross-encoder top-20 rerank mean 94.2 ms
EMBED_S, RERANK_S = 0.010, 0.094


def gpu_seconds(r):
    """local LLM GPU time (latency / in-flight requests) + per-search embedding / rerank cost."""
    per = (EMBED_S if r["retrieval"] != "bm25" else 0.0) + (RERANK_S if r["retrieval"] == "rerank" else 0.0)
    return sum(c.get("gpu_s", 0.0) for c in r.get("calls", [])) + per * r.get("n_searches", len(r.get("sub_queries", [])))


def api_cost(calls):
    return sum(llm.price(c["model"], c["in"], c["out"]) for c in calls)


def to_result(d) -> AgentResult:
    r = AgentResult(d["question"], d["answer"], copy.deepcopy(d["passages"]), list(d["cited_ids"]),
                    list(d["sub_queries"]), copy.deepcopy(d["calls"]), d["search_ms"], d.get("gpu_search_ms", 0.0),
                    d.get("n_searches", len(d["sub_queries"])), d["total_s"], d.get("error"))
    return r


def load(path):
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            out[r["qid"]] = r
    return out


def save(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(rows):
            f.write(json.dumps(rows[qid], ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llms", nargs="+", default=["haiku"])
    ap.add_argument("--retrievals", nargs="+", default=["bm25", "hybrid", "rerank"])
    ap.add_argument("--verify", nargs="+", default=["off", "on"])
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--strategy", default="research", choices=["research", "delete"],
                    help="verifier loop strategy for verify=on (delete -> files named __on-delete)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = load_evalset(a.split, a.limit)
    tun = json.load(open(ROOT / "results/verifier/tuning_train.json"))
    cfg_r = json.load(open(ROOT / "config/retrieval.json"))
    searcher = Searcher(reranker_name=cfg_r["reranker"], rerank_n=cfg_r["rerank_n"], rerank_base=cfg_r["rerank_base"],
                        extra={"input.query(wl)": cfg_r["hybrid_wl"]})
    nli = LockedNLI(NLIVerifier(t_sup=tun["nli_threshold"], t_part=tun["nli_threshold"] / 3))
    b = tun["cascade_band"]
    ver = CascadeVerifier(nli, LLMVerifier("gemini-2.5-flash-lite", tag="p4.verify"), b["lo"], b["hi"])
    checker = CitationChecker(ver)
    spent0 = llm.spent_usd()
    for ln in a.llms:
        model = LLMS[ln]
        for rn in a.retrievals:
            method = RETR[rn]
            agent = ResearchAgent(searcher, model, method, tag="p4.agent")
            base_path = OUT / f"{rn}__{ln}__off.jsonl"
            base = load(base_path)
            # the delete-strategy ablation goes to a separate dir so it is not a router config
            ver_path = OUT / f"{rn}__{ln}__on.jsonl" if a.strategy == "research" else ROOT / f"runs/grid_delete/{rn}__{ln}__on-delete.jsonl"
            veri = load(ver_path)
            lock = threading.Lock()

            def work(it):
                try:
                    return _work(it)
                except llm.BudgetExceeded:
                    raise
                except Exception as e:  # record and continue; the row is retried on the next run
                    print(f"[{rn}/{ln}] {it['qid']} failed: {type(e).__name__}: {e}"[:300], flush=True)
                    return it["qid"]

            def _work(it):
                qid = it["qid"]
                meta = {"qid": qid, "type": it["type"], "split": it["split"], "gold_ids": it["gold_ids"],
                        "retrieval": rn, "llm": ln}
                r0 = base.get(qid)
                if r0 is None or r0.get("error"):
                    t0 = time.time()
                    res = agent.run(it["question"])
                    r0 = {**meta, "verify": "off", **res.to_dict(), "wall_s": time.time() - t0}
                if "check" not in r0 and not r0.get("error"):
                    c = checker.check(r0["answer"], r0["passages"])
                    r0["check"] = {k: c[k] for k in ("citation_recall", "citation_precision", "n_sentences", "n_citations")}
                    r0["check_verdicts"] = [s["verdict"] for s in c["sentences"]]
                if not a.no_judge and "judge" not in r0 and not r0.get("error"):
                    r0["judge"] = J.judge(r0["question"], r0["answer"], r0["passages"], J.PRIMARY, tag="p4.judge")
                r0["api_cost"] = api_cost(r0.get("calls", []))
                r0["gpu_s"] = gpu_seconds(r0)
                with lock:
                    base[qid] = r0
                if "on" in a.verify and not r0.get("error"):
                    r1 = veri.get(qid)
                    if r1 is None or r1.get("error"):
                        t0 = time.time()
                        res, info = run_verified(agent, checker, it["question"], a.strategy, base=to_result(r0))
                        res.calls = [dict(c, step=c["step"]) for c in res.calls]
                        r1 = {**meta, "verify": "on" if a.strategy == "research" else "on-delete", **res.to_dict(), "verify_info": info,
                              "wall_s": r0.get("wall_s", 0) + time.time() - t0}
                        r1["check"] = info.get("after", {"citation_recall": 0.0, "citation_precision": 0.0, "n_sentences": 0})
                    if not a.no_judge and "judge" not in r1 and not r1.get("error"):
                        r1["judge"] = J.judge(r1["question"], r1["answer"], r1["passages"], J.PRIMARY, tag="p4.judge")
                    # draft cost + revise call(s) + LLM share of the verifier
                    r1["api_cost"] = api_cost(r1.get("calls", [])) + r1["verify_info"].get("verifier_cost_est", 0.0)
                    r1["gpu_s"] = gpu_seconds(r1) + NLI_S_PER_CALL * r1["verify_info"].get("verifier_calls", 0)
                    with lock:
                        veri[qid] = r1
                return qid

            t0 = time.time()
            with ThreadPoolExecutor(a.workers) as ex:
                for i, _ in enumerate(ex.map(work, items)):
                    if (i + 1) % 10 == 0:
                        print(f"[{rn}/{ln}] {i + 1}/{len(items)} {time.time() - t0:.0f}s spent ${llm.spent_usd() - spent0:.4f}",
                              flush=True)
                        save(base_path, base)
                        if "on" in a.verify:
                            save(ver_path, veri)
            save(base_path, base)
            if "on" in a.verify:
                save(ver_path, veri)
            print(f"[{rn}/{ln}] done in {time.time() - t0:.0f}s, total new spend ${llm.spent_usd() - spent0:.4f}", flush=True)


if __name__ == "__main__":
    main()
