# CiteRoute

Academic paper search with citation-verified answers and cost-aware routing, measured end to end on one RTX 3090 with a $30 API budget.

The question this project asks: for a research question, which retrieval + LLM + verification pipeline gives an answer whose citations hold up, and what is the cheapest pipeline that still clears a quality bar?

Every number below is produced by a script in `scripts/` and stored in `results/`. Failed attempts are kept in `IMPLEMENTATION.md` and `DECISIONS.md`.

> Status: Phases 0-2 complete. Phases 3-6 are being filled in as runs finish. Sections marked **in progress** are not final.

## Components

1. **Hybrid search on Vespa.** 1.14M documents: 1,040,522 arXiv cs.* abstracts plus the LitSearch, SciDocs and SciFact corpora. Rank profiles: BM25, dense HNSW (bge-small), linear fusion, RRF, and a cross-encoder rerank (bge-reranker-v2-m3). Elasticsearch BM25 serves as a baseline.
2. **Research agent.** Decomposes a question into sub-queries, searches, checks whether the results are enough and searches again, then answers with [n] citations. Generators: local Qwen2.5-7B-Instruct-AWQ (vLLM), claude-haiku-5-5, gemini-2.5-flash, claude-sonnet-5-5.
3. **Citation verifier.** Checks each sentence against each abstract it cites: supported / partially / unsupported. An NLI model (DeBERTa-v3-large) handles confident cases; uncertain ones go to an LLM (gemini-2.5-flash-lite). In the agent loop, unsupported sentences trigger a re-search and one revision; whatever is still unsupported is removed.
4. **Router.** For each query, picks the cheapest configuration from {retrieval} x {LLM} x {verifier on/off} whose predicted quality clears a bar.
5. **Serving.** FastAPI, Prometheus/Grafana, incremental arXiv indexing, a load test, and an offline interleaving A/B test. **(in progress)**
6. **MCP server.** `search_papers` and `verified_answer` tools. **(in progress)**

## Results

### 1. Retrieval (test splits; settings chosen on dev only)

nDCG@10 with a 95% bootstrap CI. Latency: LitSearch test, one client, idle GPU. API cost is $0 for every retrieval method.

| method | LitSearch (419 q) | SciFact (300 q) | SciDocs (1000 q) | p50 / p95 ms | GPU |
|---|---|---|---|---|---|
| Elasticsearch BM25, same 1.14M docs | 0.435 [0.394, 0.476] | 0.665 [0.622, 0.712] | 0.162 | 12.7 / 18.4 | none |
| Vespa BM25 (weakAnd) | 0.407 [0.369, 0.447] | 0.644 [0.600, 0.691] | 0.159 | 19.4 / 33.9 | none |
| Vespa dense (bge-small, HNSW) | 0.388 [0.348, 0.427] | 0.704 [0.659, 0.747] | 0.197 | 17.9 / 21.6 | embed |
| Vespa hybrid, RRF | 0.502 [0.461, 0.541] | 0.700 [0.657, 0.744] | 0.196 | 36.3 / 51.0 | embed |
| Vespa hybrid, linear (wl=0.3) | 0.510 [0.467, 0.551] | 0.727 [0.686, 0.767] | **0.205** | 36.6 / 49.8 | embed |
| hybrid linear + bge-reranker-v2-m3 (top 20) | **0.535** [0.494, 0.576] | **0.752** [0.712, 0.795] | 0.191 | 153.7 / 184.8 | embed + rerank |

Full table with R@100 and MRR@10: `results/tables/retrieval.md`.

- **Hybrid linear fusion beats BM25 and dense alone on all three benchmarks.** RRF is below linear fusion on all three.
- **The reranker adds +0.025 nDCG@10 on the two relevance benchmarks and costs about 117 ms p50.** It lowers SciDocs (0.205 → 0.191), whose labels are citation links rather than topical relevance.
- **Vespa BM25 trails Elasticsearch BM25 even on the same corpus**, most visibly in LitSearch R@100 (0.644 vs 0.784). A dev ablation traces this to two causes:
  - weakAnd pruning on long natural-language queries. Exact OR recovers half of the recall gap but costs 0.04 nDCG on SciFact.
  - Analyzer differences (stopwords, stemming).

  See IMPLEMENTATION.md §2.

### 2. Research agent and LLM judge

**Eval set** (`config/evalset.jsonl`, fixed split):

- 60 LitSearch queries, 30 from LitSearch dev and 30 from LitSearch test.
- 48 drafted research questions, 12 each of lookup, comparison, recent, and multi-hop. They are drafts and still need the user's review (`config/research_questions.csv`).

**Judge**: gpt-5-mini, a different family from every generator. It scores relevance, groundedness, citation quality, completeness and overall on a 1-5 scale.

Agent results (hybrid linear retrieval, 108 questions):

| generator | judge overall [95% CI] | pass (>=4) | groundedness | citation quality | LitSearch gold paper cited | API $/query |
|---|---|---:|---:|---:|---:|---:|
| claude-haiku-5-5 | 4.65 [4.55, 4.74] | 0.99 | 4.88 | 3.74 | 0.45 | 0.00089 |
| Qwen2.5-7B-Instruct-AWQ (local) | 3.25 [3.03, 3.47] | 0.51 | 3.68 | 2.63 | 0.27 | 0 (GPU) |

Judge validation (interim, without human labels yet): a second judge from a fourth model family, deepseek-v4.1-flash, rescored all 216 answers. Agreement on overall: Spearman 0.645, quadratic-weighted kappa 0.708, kappa on pass/fail 0.578 (`results/judge_agreement_all_answers.json`).

60 blind items are in `labeling/judge_validation.csv`. After labeling them, `make judge-agreement` (or `python scripts/judge_agreement.py`) recomputes judge-vs-human kappa and Spearman.

### 3. Citation verifier

SciFact dev, 340 claim-abstract pairs. Thresholds were tuned on SciFact train. Positive class = supported.

| verifier | precision | recall | F1 | LLM calls | API cost |
|---|---:|---:|---:|---:|---:|
| NLI only (DeBERTa-v3-large, local) | 0.80 | 0.79 | 0.80 | 0 | $0 |
| LLM only (gemini-2.5-flash-lite) | 0.92 | 0.66 | 0.77 | 340 | $0.0204 |
| cascade NLI → LLM | 0.90 | 0.71 | 0.79 | 111 (33%) | $0.0067 |

The cascade keeps most of the LLM's precision at a third of its cost.

Agent-loop effect and failure taxonomy: **in progress**.

### 4. Router: **in progress**

### 5. Serving, load test, A/B: **in progress**

## Cost

**in progress**: the final table will come from `python scripts/cost_report.py --markdown`.

## Limitations

- **Human labels**: none had been entered at the time of writing. Judge and verifier validation are judge-vs-judge and NLI-vs-LLM agreement only.
- **Research questions**: the 48 questions were drafted by the system author and have not been reviewed by a domain expert.
- **One machine**: all latency numbers come from a single Windows host (Docker Desktop / WSL2).
- **API costs**: estimates from logged tokens times the Letsur list price, not invoices.

## Reproduce

See `PLAN.md` for the layout. Main entry points:

```
python scripts/download_data.py && python -m citeroute.data.prepare litsearch scidocs scifact arxiv
docker compose up -d vespa                      # then deploy vespa/app (see scripts in IMPLEMENTATION.md)
python -m citeroute.search.embed <source>; python -m citeroute.search.feed <source>
bash scripts/tune_dev.sh; bash scripts/final_retrieval.sh; python scripts/make_tables.py
python scripts/run_agent.py --model claude-haiku-5-5 --method hybrid_linear --split all --judge --judge2
bash scripts/run_grid_all.sh; python scripts/analyze_grid.py; python scripts/run_router.py
```
