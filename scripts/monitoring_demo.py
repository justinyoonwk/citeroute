"""Drive mixed traffic through the API, then snapshot Prometheus metrics -> results/monitoring/snapshot.json.
Paid calls: a handful of /answer requests (~$0.02). Also sends invalid requests to exercise the failure log."""
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
API, PROM = "http://127.0.0.1:8090", "http://127.0.0.1:9090"
qs = [json.loads(l)["question"] for l in open(ROOT / "config/evalset.jsonl", encoding="utf-8")]
rng = random.Random(0)
c = httpx.Client(timeout=300)


def search(i):
    m = ["bm25", "hybrid_linear", "hybrid_rerank"][i % 3]
    return c.get(f"{API}/search", params={"q": rng.choice(qs), "method": m, "k": 10}).status_code


with ThreadPoolExecutor(4) as ex:
    codes = list(ex.map(search, range(300)))
bad = [c.get(f"{API}/search", params={"q": "x", "method": "no_such_method"}).status_code for _ in range(3)]
answers = []
for q, cfg in [(qs[60], "hybrid__haiku__on"), (qs[70], "rerank__haiku__on"), (qs[80], "hybrid__flash__off"),
               (qs[90], "bm25__haiku__off"), (qs[100], None), (qs[105], None)]:
    t = time.time()
    r = c.post(f"{API}/answer", json={"question": q, "config": cfg})
    answers.append({"config_req": cfg, "status": r.status_code, "s": round(time.time() - t, 1),
                    "config": r.json().get("config") if r.status_code == 200 else None,
                    "cost": r.json().get("cost_usd") if r.status_code == 200 else None,
                    "detail": None if r.status_code == 200 else r.text[:160]})
time.sleep(12)  # let Prometheus scrape
queries = {
    "request_rate_by_endpoint_status": 'sum by (endpoint, status) (increase(citeroute_requests_total[10m]))',
    "search_p50_by_method_s": 'histogram_quantile(0.5, sum by (le, method) (rate(citeroute_request_seconds_bucket{endpoint="search"}[10m])))',
    "search_p95_by_method_s": 'histogram_quantile(0.95, sum by (le, method) (rate(citeroute_request_seconds_bucket{endpoint="search"}[10m])))',
    "stage_p95_s": 'histogram_quantile(0.95, sum by (le, stage) (rate(citeroute_stage_seconds_bucket[10m])))',
    "api_cost_usd_by_stage_model": 'sum by (stage, model) (citeroute_api_cost_usd_total)',
    "verifier_verdicts": 'sum by (verdict) (citeroute_verifier_verdicts_total)',
    "configs_served": 'sum by (config) (citeroute_config_used_total)',
    "vespa_docs": 'content_proton_documentdb_documents_active_last',
}
snap = {}
for k, q in queries.items():
    r = httpx.get(f"{PROM}/api/v1/query", params={"query": q}).json()
    snap[k] = [{"labels": x["metric"], "value": x["value"][1]} for x in r["data"]["result"]]
out = {"search_status_counts": {s: codes.count(s) for s in set(codes)}, "bad_request_status": bad, "answers": answers,
       "prometheus": snap, "failed_log_lines": sum(1 for _ in open(ROOT / "logs/failed_requests.jsonl", encoding="utf-8"))
       if (ROOT / "logs/failed_requests.jsonl").exists() else 0}
(ROOT / "results/monitoring").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "results/monitoring/snapshot.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "prometheus"}, indent=1))
for k, v in snap.items():
    print(k, [(x["labels"], x["value"][:8]) for x in v][:6])
