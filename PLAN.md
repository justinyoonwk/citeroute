# CiteRoute plan (written in Phase 0, 2026-11-29)

This file holds the initial plan. Changes made during the work go to DECISIONS.md, and current status goes to PROGRESS.md.

## Goal

Build a measured academic-search stack: hybrid retrieval on Vespa, a research agent with citations, a citation verifier, and a cost-aware router. Each part comes with an eval, ablations, and failure analysis. The total paid API budget is $30.

## Resources (checked)

| item | value |
|---|---|
| GPU | 1x RTX 3090 24 GB, driver 572.61 (CUDA 12.8). GPU is visible inside Docker (`--gpus all` tested). |
| RAM / CPU | 32 GB / 16 threads. Docker Desktop (WSL2) gets 16 GB. |
| disk | 81 GB free on C: |
| OS | Windows 10. No tmux, so long jobs run with `nohup ... > logs/x.log &` from Git Bash. |

## Data (checked 2026-11-29, details in docs/data.md)

| dataset | source used | license | size | role |
|---|---|---|---|---|
| arXiv metadata | HF `librarian-bots/arxiv-metadata-snapshot` (weekly mirror of the Kaggle Cornell-University/arxiv dump, updated 2026-10-27) | CC0 1.0 (metadata) | 11 parquet files, 2.7 GB | agent corpus: cs.* abstracts |
| LitSearch | HF `princeton-nlp/LitSearch` (`query`, `corpus_clean`) | no license tag on HF. We use it for research evaluation only. | 597 queries, about 64k papers (6 x 10.7k) | retrieval benchmark and agent eval queries |
| SciDocs (BEIR) | HF `BeIR/scidocs` + `BeIR/scidocs-qrels` | CC BY-SA 4.0 | 25,657 docs, 1,000 queries, 29,928 qrels | retrieval benchmark |
| SciFact (BEIR) | HF `BeIR/scifact` + `BeIR/scifact-qrels` | CC BY-SA 4.0 | 5,183 docs, 1,109 queries (300 test qrels queries) | retrieval benchmark |
| SciFact claims | `scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | CC BY-NC 2.0 | claims train/dev/test with SUPPORT/CONTRADICT rationales | verifier evaluation |
| ALCE | definitions only (Gao et al. 2023, arXiv:2305.14627, repo MIT) | - | - | citation precision/recall definition |

Corpus decision: index all arXiv papers with any `cs.*` category, plus the LitSearch, SciDocs and SciFact corpora as separate `source` values in the same Vespa schema. Each benchmark is evaluated with a `source` filter, so its qrels stay valid. The cs.* count is measured once the download finishes. If it is over 1M, we keep the 2015+ papers.

## Directory layout

```
citeroute/
  .env                    secrets (gitignored)
  config/                 prices, model choices, configs
  src/citeroute/
    llm.py                single LLM client (cache, retry, cost log, budget guard)
    data/                 loaders for arXiv, LitSearch, BEIR, SciFact
    search/               Vespa app, feeding, query client, rank profiles, ES baseline
    agent/                research agent
    eval/                 retrieval metrics, judge, eval-set builder
    verify/               citation verifier (NLI, LLM, cascade), ALCE metrics
    router/               config runner, features, router models, baselines
    serve/                FastAPI app, incremental indexer, metrics
    mcp/                  MCP server
  vespa/                  Vespa application package (schema, services.xml)
  scripts/                runnable entry points (each produces a results file)
  results/                generated tables and figures (committed)
  labeling/               files for human labels + Streamlit UI
  docs/                   api.md, data.md, phase notes
  logs/                   cost.jsonl and run logs (gitignored except .gitkeep)
  data/, cache/, runs/    raw data, embeddings, LLM cache (gitignored)
  docker-compose.yml      Vespa, vLLM, ES, API, Prometheus, Grafana
```

## Models

| role | model | why |
|---|---|---|
| embedding | BAAI/bge-small-en-v1.5 (384-d, local GPU) | small, fast, strong on BEIR for its size |
| reranker | BAAI/bge-reranker-base or cross-encoder/ms-marco-MiniLM-L-6-v2 (local), picked on dev | |
| local LLM | Qwen2.5-7B-Instruct-AWQ on vLLM v0.10.1.1 (Docker) | free. 4-bit leaves GPU memory for the embedder, reranker and NLI. |
| API LLM (cheap) | claude-haiku-5-5 ($0.10 / $0.50 per 1M) | cheap; a different family from the judge |
| API LLM (mid, router top tier) | gemini-2.5-flash ($0.30 / $2.50) | the stronger generator for the router; a different family from the judge |
| frontier (small samples only) | claude-sonnet-5-5 ($2 / $10) | optional top config on a subset in Phase 4, if budget allows |
| judge (primary) | gpt-5-mini, reasoning effort low ($0.25 / $2.00) | GPT family, different from all generators (Qwen, Claude, Gemini) |
| judge (second, for agreement) | deepseek-v4.1-flash-1017 ($0.14 / $0.56) | a fourth family, used for judge-judge agreement before human labels exist |
| verifier NLI | DeBERTa-v3 MNLI/FEVER/ANLI checkpoint (local) | free first stage of the cascade |
| verifier LLM fallback | gemini-2.5-flash-lite ($0.10 / $0.40) | cheap; local Qwen also measured as a free alternative |
| interleaving preference judge | gemini-2.5-flash-lite | cheap bulk judgment |
| eval question drafts | gpt-5-mini | about 100 questions, small cost |

## Cost estimate (assumptions, to be re-measured on 10 to 20 items before each bulk run)

Token assumptions:

- **Agent run:** 3 calls, about 7.5k input and 0.8k output tokens in total. This covers decomposition, a sufficiency check, and an answer over about 12 passages.
- **Judge call:** about 5k input and 0.8k output tokens, including reasoning.
- **Verifier pair:** about 500 input and 50 output tokens.

Cost per unit (USD):

| model | agent run | judge call | verifier pair |
|---|---:|---:|---:|
| gemini-2.5-flash-lite | 0.0011 | 0.0008 | 0.00007 |
| claude-haiku-5-5 | 0.0012 | 0.0009 | 0.00008 |
| gpt-4.1-mini | 0.0043 | 0.0033 | 0.00028 |
| gpt-5-mini | 0.0045 (with reasoning) | 0.0029 | 0.00023 |
| gemini-2.5-flash | 0.0055 (with reasoning) | 0.0035 | 0.00028 |
| deepseek-v4.1-flash-1017 | 0.0015 | 0.0012 | 0.0001 |
| claude-sonnet-5-5 | 0.023 | 0.018 | 0.0015 |
| gpt-5.4 | 0.031 | 0.025 | 0.002 |

Estimated paid usage per phase:

| phase | work | est. calls | est. cost | allocation |
|---|---|---|---:|---:|
| P2 | agent runs, 100 queries x 2 API tiers x about 2 (dev iterations) | 400 runs | 1.4 | |
| P2 | judge: primary on 400 answers, second judge on 150 | 550 | 1.4 | |
| P2 | eval question drafts, gpt-5-mini | 10 | 0.05 | |
| P2 | judge validation, gpt-5.4 on 50 samples (optional, if human labels are slow) | 50 | 1.3 | |
| P2 total | | | 4.2 | 8 |
| P3 | LLM verifier on SciFact dev pairs, LLM-only and cascade, flash-lite | 2,000 pairs | 0.2 | |
| P3 | verifier loop in the agent: regeneration plus re-judge, 100 queries x 2 tiers | 400 runs + 400 judge | 2.0 | |
| P3 total | | | 2.2 | 5 |
| P4 | 100 queries x 3 retrieval x 3 LLM x verifier on/off (18 configs; haiku plus gemini-flash paid) | 1,200 paid runs + 1,800 judge | 10.0 | 11 |
| P4 | optional: sonnet on 1 to 2 configs, 100 queries | 200 | 5.0 | only if P2 and P3 come in under allocation |
| P5 | interleaving judgments, flash-lite, 300 comparisons | 300 | 0.3 | 3 |
| reserve | | | | 3 |
| **total (without the sonnet option)** | | | **about 17** | **30** |

The biggest single item is the judge in Phase 4. Fallbacks if measured costs are higher:

1. judge reasoning effort `minimal`
2. fewer queries (100 to 60)
3. drop the mid API tier from verifier-on configs

## Time estimate (wall clock, single machine)

| phase | estimate | main risks |
|---|---|---|
| P0 | 1 h | |
| P1 | 6 h | Vespa on Windows/WSL memory, embedding about 1M docs (about 15 min on a 3090), ES comparison |
| P2 | 5 h | vLLM in Docker on WSL2, eval set quality |
| P3 | 5 h | NLI quality on scientific text, partial-support label |
| P4 | 6 h | full grid runtime: the local 7B model is the slowest stage |
| P5 | 5 h | Prometheus/Grafana wiring, load test on one machine |
| P6 | 2 h | |
| total | about 30 h | |

## Splits (fixed before any tuning)

- **LitSearch:** 597 queries split by seed 0, stratified by `query_set`: 30% dev and 70% test. Tuning uses dev only.
- **SciDocs and SciFact retrieval:**
  - SciFact tuning uses the BEIR train qrels (920 pairs) as dev; BEIR test is reported only.
  - SciDocs has only a test split. It is report-only, and no tuning is done on it.
- **SciFact claims (verifier):** dev is used for thresholds and cascade settings. Test labels are not public, so the verifier is reported on dev with cross-validation over the thresholds, or on a held-out half of dev fixed at the start.
- **Agent eval set:** questions are split 50/50 into dev and test with a fixed seed. Router results are reported on the test half and on held-out folds.

## Risks and mitigations

| risk | mitigation |
|---|---|
| Vespa memory on Docker Desktop (16 GB) with about 1M docs and HNSW | 384-d bfloat16 vectors (about 0.8 GB). If it does not fit, cut the arXiv corpus to 2018+. |
| vLLM image does not run on WSL2 or the driver | try 2 vLLM versions, then fall back to llama.cpp server or HF transformers with batching. Record the choice. |
| GPU contention between vLLM and embedder, reranker, NLI | vLLM `--gpu-memory-utilization 0.55` with AWQ 4-bit. The others are small models. |
| Judge bias (self-preference, position) | judge family differs from generators; second judge from another family; human labels file; for pairwise, randomize order and check position bias |
| Budget overrun | per-phase measurement on 10 to 20 items before bulk runs, cost guard at $27, cache everything |
| No human labels during the run | judge-judge agreement as the interim check, marked as such. `make judge-agreement` recomputes once labels arrive. |
| LitSearch corpus overlaps with arXiv papers | agent search deduplicates by normalized title; benchmark eval uses source filters |
