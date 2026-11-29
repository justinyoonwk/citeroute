# CiteRoute

Academic paper search with citation-verified answers and cost-aware routing. It runs on one RTX 3090, and every component is measured within a $30 API budget. Total API spend was **$10.37**.

The project asks three questions about research questions over 1.14M scientific abstracts:

1. Which retrieval + LLM + verification pipeline gives answers whose citations hold up?
2. What does verification cost?
3. Can a router pick the cheapest pipeline that still clears a quality bar?

Every number below comes from a script in `scripts/` and is stored in `results/`. Failed attempts and the reasons for each change are in `IMPLEMENTATION.md` and `DECISIONS.md`. Where a number has not been validated by a human, the text says so.

## What is in the repo

```
question ─► router (per-query, logistic on query embedding + features)
              │ picks retrieval × LLM × verifier
              ▼
   research agent: decompose → search (≤2 rounds) → answer with [n] citations
      │                 │
      │                 └─ Vespa, 1.14M docs: BM25 | dense HNSW | hybrid linear/RRF | + bge-reranker-v2-m3
      ▼
   citation verifier: each sentence × each cited abstract
      NLI (DeBERTa-v3-large) ─(0.02 < p < 0.99)─► LLM → re-search + revise once → drop unsupported
      ▼
   FastAPI (/search, /answer) ─► Prometheus/Grafana · failed-request log · MCP server (search_papers, verified_answer)
```

| component | implementation |
|---|---|
| corpus | 1,040,522 arXiv cs.* abstracts (CC0 metadata snapshot of 2026-10-27), plus the LitSearch (64k), SciDocs (26k) and SciFact (5k) corpora, all in one Vespa schema with a `source` field |
| retrieval | Vespa 8.788 rank profiles: bm25, dense, hybrid_linear, hybrid_rrf. External cross-encoder rerank. Elasticsearch 8.15 BM25 as a baseline |
| generators | Qwen2.5-7B-Instruct-AWQ (vLLM, local), claude-haiku-5-5, gemini-2.5-flash, claude-sonnet-5-5. All run non-thinking (see IMPLEMENTATION.md §3) |
| judge | gpt-5-mini, primary (a different family from every generator). deepseek-v4.1-flash, second judge |
| verifier | NLI DeBERTa-v3-large, gemini-2.5-flash-lite or local Qwen, and an NLI→LLM cascade |
| serving | FastAPI, Prometheus + Grafana (10-panel dashboard), incremental arXiv indexer, load tests, interleaving A/B, MCP server |

## Results

### 1. Retrieval (test splits; every setting chosen on dev only)

Metric: nDCG@10 with a 95% bootstrap CI. Latency: LitSearch test, one sequential client, idle GPU. API cost is $0 for every retrieval method.

| method | LitSearch (419 q) | SciFact (300 q) | SciDocs (1000 q) | p50 / p95 ms | GPU |
|---|---|---|---|---|---|
| Elasticsearch BM25 (same 1.14M docs) | 0.435 [0.394, 0.476] | 0.665 [0.622, 0.712] | 0.162 | 12.7 / 18.4 | - |
| Vespa BM25 (weakAnd) | 0.407 [0.369, 0.447] | 0.644 [0.600, 0.691] | 0.159 | 19.4 / 33.9 | - |
| Vespa dense (bge-small, HNSW) | 0.388 [0.348, 0.427] | 0.704 [0.659, 0.747] | 0.197 | 17.9 / 21.6 | embed |
| Vespa hybrid RRF | 0.502 [0.461, 0.541] | 0.700 [0.657, 0.744] | 0.196 | 36.3 / 51.0 | embed |
| Vespa hybrid linear | 0.510 [0.467, 0.551] | 0.727 [0.686, 0.767] | **0.205** | 36.6 / 49.8 | embed |
| hybrid linear + bge-reranker-v2-m3 (top 20) | **0.535** [0.494, 0.576] | **0.752** [0.712, 0.795] | 0.191 | 153.7 / 184.8 | embed + rerank |

R@100 and MRR are in `results/tables/retrieval.md`.

- **Hybrid linear fusion beats each single retriever on every benchmark.** RRF is lower than linear fusion on all three.
- **The reranker adds +0.025 nDCG@10 on LitSearch and SciFact for about 117 ms more p50.** It lowers SciDocs, whose labels are citation links rather than relevance.
- **Vespa BM25 is below Elasticsearch BM25 on the same corpus**, mostly in deep recall on long natural-language queries (LitSearch R@100 0.644 vs 0.784). A dev ablation traces this to weakAnd pruning and analyzer differences: exact OR recovers half the gap but costs 0.04 nDCG@10 on SciFact. ES was also faster for BM25 here: p50 13-15 ms vs 19.6 ms, measured back to back. This is reported as found, not tuned away.

### 2. Research agent and LLM judge

**Eval set:** 108 questions with a fixed dev/test split.

- 60 LitSearch queries.
- 48 drafted research questions: lookup, comparison, recent, and multi-hop, 12 each. They are not reviewed yet; see "Your tasks".

**Scoring:** the judge rates relevance, groundedness, citation quality, completeness and overall, each 1-5. Pass = overall >= 4.

| generator (hybrid retrieval) | judge overall [95% CI] | pass | groundedness | LitSearch gold paper cited | API $/query |
|---|---|---:|---:|---:|---:|
| claude-haiku-5-5 | 4.65 [4.55, 4.74] | 0.99 | 4.88 | 0.45 | 0.00089 |
| gemini-2.5-flash | 4.51 [4.36, 4.65] | 0.89 | - | - | 0.00192 |
| claude-sonnet-5-5 (rerank) | 4.62 [4.49, 4.74] | 0.93 | - | - | 0.01525 |
| Qwen2.5-7B-AWQ, local | 3.25 [3.03, 3.47] | 0.51 | 3.68 | 0.27 | 0 (GPU 1.8 s) |

**Judge validation (interim, no human labels yet).** A second judge from a fourth model family rescored all 216 Phase 2 answers. On overall, Spearman was 0.645, quadratic kappa 0.708, and kappa on pass/fail 0.578.

60 blind items are ready in `labeling/judge_validation.csv`.

### 3. Citation verifier

**On SciFact dev:** 340 claim-abstract pairs. Thresholds were tuned on SciFact train. Positive class = supported.

| verifier | precision | recall | F1 | LLM calls | API $ |
|---|---:|---:|---:|---:|---:|
| NLI only (DeBERTa-v3-large) | 0.80 | 0.79 | 0.80 | 0 | 0 |
| gemini-2.5-flash-lite only | 0.92 | 0.66 | 0.77 | 340 | 0.0204 |
| cascade NLI → flash-lite (used in the grid) | 0.90 | 0.71 | 0.79 | 111 (33%) | 0.0067 |
| Qwen2.5-7B only (local) | 0.90 | 0.76 | 0.82 | 340 | 0 |
| **cascade NLI → Qwen2.5-7B** | **0.90** | **0.79** | **0.84** | 111 | 0 |

- The cascade sends only the uncertain third of the pairs to the LLM and keeps most of the LLM's precision.
- The local 7B model was a better verifier than the cheap API model. This was measured after the grid had already used flash-lite.

**In the agent loop:** 108 questions, the same queries on and off. Citation P/R are ALCE-style, measured with the cascade verifier.

| retrieval / LLM | judge off → on | cit. precision off → on | cit. recall off → on | sentences | extra API $/q |
|---|---|---|---|---|---:|
| hybrid / haiku | 4.65 → 4.53 (p=0.13) | 0.73 → 0.87 | 0.63 → 0.86 | 6.2 → 5.1 | 0.0011 |
| rerank / sonnet | 4.62 → 4.55 (p=0.27) | 0.82 → 0.96 | 0.66 → 0.92 | 9.4 → 7.2 | 0.0151 |
| hybrid / local Qwen | 3.25 → 3.32 (p=0.51) | 0.69 → 0.79 | 0.57 → 0.87 | 5.0 → 3.2 | 0.0005 |

All 10 pairs are in `results/tables/verifier_loop.md`; every citation P/R change has p < 0.01.

- **The loop raises citation precision and recall in every configuration.** The judge score drops slightly because completeness falls (1-2 sentences removed per answer).
- **Caveat:** the same verifier family both prunes and measures, so these citation gains are optimistic.

**Strategy ablation** (hybrid / haiku):

| strategy | judge | cit. precision | cit. recall | API $/q |
|---|---:|---:|---:|---:|
| off | 4.65 | 0.73 | 0.63 | 0.00089 |
| delete unsupported only | 4.50 | 0.89 | 0.84 | 0.00113 |
| re-search + revise, then delete | 4.53 | 0.87 | 0.86 | 0.00202 |

Re-search and revision cost 2x and bought almost nothing over plain deletion.

**Failure taxonomy.** We took 160 sentences flagged before the loop, across 4 configs, and had gpt-5-mini classify them. These labels are LLM-assigned and not yet checked by a person.

| type | share |
|---|---:|
| verifier error (the abstract does support the sentence) | **62%** |
| no evidence in any retrieved abstract | 16% |
| wrong document cited | 10% |
| over-generalization | 9% |
| number distorted | 0.6% |

The biggest error source is the verifier, not the generator. Two patterns dominate:

- Sentences about the abstracts themselves ("none of the abstracts compare X").
- Claims whose parts come from different citations ("2-3x on T5-XXL [3] and 2-2.5x on Chinchilla [4]"). Pairwise sentence-abstract checking cannot verify these.

The MCP demo shows the consequence: a recency question returned "could not verify any statement" (`results/mcp_demo.txt`).

### 4. Cost-aware router

**Grid:** 20 configurations ({bm25, hybrid, rerank} × {local, haiku, flash} × verifier {off, on}, plus sonnet on rerank) × 108 questions, every answer judged. Cost = API list price + GPU seconds × $0.30/h, an RTX 3090 rental proxy. Per-config results are in `results/tables/grid.md`.

**Router:** one logistic model per config on the query's bge-small embedding (PCA to 16 dims) plus 10 handcrafted features. It picks the cheapest config with P(pass) >= p\*.

**Evaluation:**

- 5 splits: the fixed dev→test split plus 4 random stratified 50/50 splits. CIs are across splits.
- Baselines: always-cheapest, always-best, always-most-expensive, random, a keyword rule, and the oracle.
- The strictest baseline is the **best random mixture of any two fixed configs**, chosen with hindsight.

![router](results/figures/router_pareto_bar4.png)

| pass definition | router operating point | pass | cost $/q | best fixed-config mixture at same cost | oracle |
|---|---|---:|---:|---:|---|
| judge >= 4 | p\*=0.9 | 0.900 | 0.00076 | 0.908 | 1.000 at $0.00027 |
| judge >= 4 | p\*=0.99 | 0.996 | 0.00090 | 0.991 | |
| judge = 5 | p\*=0.5 | 0.622 | 0.00088 | 0.658 | 0.993 at $0.00058 |
| judge >= 4 and cit. precision >= 0.8 | p\*=0.99 | 0.759 | 0.0129 | 0.810 | 1.000 at $0.00047 |

**Result: per-query routing on question features did not beat the best fixed-config mixture.**

- The router matches the mixture within about ±0.03 at the high-pass end and falls below it at lower costs.
- The reason is measurable: held-out AUC for predicting whether a given config passes a query, from query features, is 0.42-0.63, close to chance (`results/router/pass_predictability.json`).
- The oracle shows large headroom: 100% pass at 30% of haiku's cost, by using the local model on the half of the queries it can handle.
- But the question text alone does not reveal which half that is.

**Escalation routing.** We simulated it offline from the logs: draft with local Qwen, then escalate to haiku if the verifier finds low citation recall.

- The verifier signal predicts local failure better than query features (AUC 0.69).
- But verifying the draft costs about $0.0003. Combined with the draft, that makes escalation more expensive than calling haiku directly (pass 0.93 at $0.00117 vs 0.99 at $0.00089).
- At these prices, a cheap API model dominates, and routing only pays when the strong model is both much more expensive and actually better.

Other measured findings:

- **sonnet** gave no judge gain over haiku (4.62 vs 4.65) at 17x the cost.
- **The judge barely rewards citation precision:** haiku-off has the highest judge score and the lowest citation precision. A product that cares about citations needs the citation criterion explicitly in its pass definition.

### 5. Serving and operations

**Load test** (`results/tables/loadtest.md`, `results/figures/loadtest.png`). No LLM calls. Single Windows host, Docker Desktop/WSL2.

- **Engine (vespa-fbench, BM25 over 1.04M docs, top 10).** Throughput saturates at about 290 QPS (16-32 clients). p50 is 33.5 ms at 1 client and 51.8 ms at 16. p99 is 131 ms at 16 clients and 521 ms at 64.
- **API (FastAPI /search, one uvicorn worker, open-loop):**

  | method | sustained QPS | p50 / p99 ms at that rate | bottleneck when pushed past it |
  |---|---:|---|---|
  | bm25 | 160 (not saturated) | 49.5 / 112.9 | Vespa |
  | hybrid linear | 40 | 63.9 / 120.5 | query embedding, serialized on one GPU lock: embed 15 → 451 ms at 80 QPS |
  | hybrid + rerank | 8 | 247 / 408 | cross-encoder: rerank 95 → 1,700 ms at 12 QPS. Throughput capped at about 9 QPS |

  The next steps for serving are batching the embedding and rerank calls across requests and running more API workers. The search engine is not the limit.

- **Incremental indexing** (`scripts/incremental_index.py`). New arXiv cs.* papers are fetched from the arXiv API, embedded, and PUT into the live index with no reindex or redeploy.
  - 200 papers published up to 2026-11-25 became searchable in 11.6 ms p50 (58.6 ms max) after their PUT.
  - A second run found 0 new papers, so the state file works.
  - The job is meant to be scheduled (for example hourly); no scheduler was installed on this machine.
- **Monitoring.** Prometheus scrapes the API and Vespa. Grafana provisions a 10-panel dashboard: request rate, error rate, latency p50/p95/p99 per method and per stage, API cost per stage and model, verifier verdict distribution, configs served, and Vespa metrics. Failed requests are appended to `logs/failed_requests.jsonl` with the payload and trace. A traffic snapshot is in `results/monitoring/snapshot.json`.
- **Offline A/B by team-draft interleaving.** This is a simulation: gemini-2.5-flash-lite plays the user and decides which results it would open.

  | comparison (queries) | wins A : B : ties | sign test p | agreement with qrels-based nDCG direction |
  |---|---|---:|---:|
  | hybrid vs hybrid+rerank (LitSearch test, 419) | 106 : **184** : 129 | 5e-6 | 70% |
  | bm25 vs hybrid (LitSearch test, 419) | 76 : **219** : 124 | 3e-17 | 76% |
  | hybrid vs hybrid+rerank (agent eval questions over arXiv, 108) | 37 : 35 : 36 | 0.91 | n/a (no qrels) |

  - On LitSearch the simulated preference agrees with offline nDCG.
  - On the agent questions over arXiv, the reranker's advantage is not detectable at n=108.
  - The simulated user shows real-user-like position bias (click rate 0.64 at rank 1 vs 0.23 at rank 9). Team-draft's randomization is what keeps that from biasing the comparison.
  - Cost of the three runs: $0.09.

### 6. MCP server

`src/citeroute/mcp/server.py` exposes `search_papers(query, k, method, year_min)` and `verified_answer(question, config)`. It was tested end to end over stdio (`scripts/test_mcp.py`); outputs are in `results/mcp_demo*.txt`. To register:

```
claude mcp add citeroute -- <repo>/.venv/Scripts/python -m citeroute.mcp.server   # needs the API on :8090
```

## Cost

| phase | API cost (USD) | allocation |
|---|---:|---:|
| P0 API probes | 0.00 | - |
| P2 agent runs + two judges | 1.08 | 8 |
| P3 verifier (SciFact, taxonomy, validation sample) | 0.16 | 5 |
| P4 grid: 20 configs × 108 questions, judged | 9.04 | 11 |
| P5 interleaving A/B | 0.09 | 3 |
| serving / MCP demo calls | 0.00 | - |
| **total** | **10.37** | 30 |

Notes on the spend:

- About $1.8 went to runs that were later discarded because of the hidden-thinking bug (IMPLEMENTATION.md §3). They are archived, not deleted.
- The largest items are the judge, gpt-5-mini ($3.92 across 2,596 calls), and the sonnet premium tier ($3.61 for 2 configs × 108 questions). haiku cost $0.94 in total. Per-model costs are in `results/tables/cost.md`.
- Costs are logged tokens × the Letsur list price; they are not invoices. Local GPU work is not included in the API cost.

## Limitations

- **No human labels yet.** Judge validation (judge vs judge) and verifier validation (NLI vs LLM, kappa 0.48) are interim.
- **The failure taxonomy is LLM-assigned.**
- **The 48 research questions** were drafted by the system author and have not been reviewed.
- **Citation precision/recall for verify-on configs** is measured with the same verifier family that pruned the answers. That is optimistic.
- **108 questions is small.** Router CIs are across 5 splits of the same 108 questions, not independent samples.
- **Single host, single machine.** Latencies in the agent grid are not comparable across configs, because cached LLM calls are reused. Serving latency is only from the load test.
- **The A/B test is a simulation with an LLM user.** Its agreement with qrels is 70-76% per query.

## Your tasks (manual)

1. **Label `labeling/judge_validation.csv`** (60 answers) and `labeling/verifier_validation.csv` (80 sentence-abstract pairs). Use `.venv/Scripts/streamlit run labeling/app.py`. The guide is `labeling/GUIDE.md`.
2. **Recompute** with `make judge-agreement` and `make verifier-agreement`. Without make, run `python scripts/judge_agreement.py` and `python scripts/verifier_agreement.py`.
3. **Review the drafted research questions** in `config/research_questions.csv`.

## Reproduce

```
uv venv --python 3.11 .venv && uv pip install -e . torch sentence-transformers ... (see docs/api.md, PLAN.md)
python scripts/download_data.py && python -m citeroute.data.prepare litsearch scidocs scifact arxiv
docker compose up -d vespa && (deploy vespa/app)            # zip vespa/app, POST to :19071 prepareandactivate
for s in litsearch scidocs scifact arxiv; do python -m citeroute.search.embed $s; python -m citeroute.search.feed $s; done
bash scripts/tune_dev.sh && bash scripts/tune_dev2.sh && bash scripts/final_retrieval.sh
python scripts/es_bm25.py index && python scripts/es_bm25.py add-arxiv && python scripts/es_bm25.py eval --bench litsearch
python scripts/eval_verifier.py tune && python scripts/eval_verifier.py eval --llm gemini-2.5-flash-lite
python scripts/build_evalset.py && python scripts/run_agent.py --model claude-haiku-5-5 --method hybrid_linear --split all --judge --judge2
bash scripts/run_grid_all.sh && python scripts/analyze_grid.py && python scripts/run_router.py --bar 4
python scripts/escalation_router.py && python scripts/router_vs_hull.py && python scripts/router_auc.py
bash scripts/loadtest_all.sh && python scripts/loadtest_report.py
python scripts/interleave_ab.py --a hybrid_linear --b hybrid_rerank --queries litsearch_test --sources litsearch
bash scripts/serve.sh   # Vespa + Prometheus + Grafana in compose, API on :8090
python scripts/make_tables.py && python scripts/cost_report.py --markdown
```

LLM responses are cached in `cache/llm.sqlite` (not committed), so re-running reuses identical calls at no cost.
