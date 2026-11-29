# Implementation notes: design decisions, failed attempts, and what changed

This file records how the system was built, what did not work, and why each change was made. Short entries live in `DECISIONS.md`; this file adds the context. All numbers come from files in `results/`.

## 1. Infrastructure

### One Vespa schema for four corpora

Each benchmark's qrels refer to its own corpus. So we index arXiv cs.* (1,040,522 papers), LitSearch (64,183), SciDocs (25,657) and SciFact (5,183) in a single `paper` document type, with a `source` attribute. Every benchmark query adds `source contains "<bench>"`. One deployment serves both the evaluations and the agent, and the qrels stay valid.

A side effect: BM25 IDF statistics come from all 1.14M documents, not from the benchmark corpus alone. Section 2 shows that this matters when comparing engines.

### Embeddings outside Vespa

We embed with bge-small-en-v1.5 on the GPU from Python. 1.04M arXiv abstracts took 506 s (about 2,050 docs/s, sorted by length so batches have similar padding).

We send the vectors to Vespa as bfloat16 hex strings. That is 1,536 characters per document instead of about 3 KB of JSON floats. Feeding the 1.04M arXiv documents took 565 s with `vespa-feed-client` inside the container, with 0 errors.

Query embedding also happens in Python, so latency can be split into embed / Vespa / rerank stages. A Vespa-side embedder would be cleaner for serving, but it would hide that split.

### Windows-specific problems that would have corrupted measurements

| problem | symptom | fix |
|---|---|---|
| `localhost` from Python's `requests` | every POST to Vespa took 55 ms; curl took 6 ms | use `127.0.0.1` (12 ms). Without this fix every latency number in the project would be about 45 ms too high. |
| Vespa query syntax in raw query text | the first final run crashed on a SciDocs query containing `*` (prefix syntax). 251 of the 1,000 SciDocs test queries contain `:`, which Vespa reads as `field:term`. | `clean_query()` strips `*` and `:`. All final numbers were re-run. The crashed run is kept in `logs/final_retrieval_run1_crashed.log`. |
| control characters in SciDocs abstracts | 3 documents rejected with HTTP 400 | strip code points 0x00-0x1F during preprocessing |
| Windows commit limit (pagefile) | loading the second cross-encoder in the grid process failed with `os error 1455`. A parallel NLI process hit CUDA OOM with 16 GB reported free. | stop Elasticsearch while the grid runs, and run one GPU process at a time. With WDDM, GPU allocations also need system commit. |
| empty env var | `CUDA_VISIBLE_DEVICES=""` is dropped on Windows | use `-1` |
| Docker image pull stall | the vLLM pull sat at 27 of 28 layers with the network idle | kill and re-pull (finished layers are reused) |
| disk | free space fell from 81 GB to 15 GB (vLLM image, models, Vespa index) | kept watching it. Only files we created would have been deleted. |

## 2. Retrieval (Phase 1)

### Dev-only tuning

We tuned on LitSearch dev (179 queries) and SciFact dev (BEIR train qrels, 400 queries). SciDocs has no dev split, so it was never used for any choice. The choices were:

- **hybrid_linear weight:** wl = 0.3. Mean dev nDCG@10 was 0.6506 for 0.3 and 0.6507 for 0.2, a tie, so we kept the schema default.
- **Reranker:**
  - LitSearch dev: bge-reranker-v2-m3 scored 0.560, against 0.513 for bge-reranker-base and 0.487 for ms-marco-MiniLM-L-6. bge-reranker-base also gave no gain on SciFact dev.
  - Reranking the top 20 was as good as the top 50 on LitSearch dev (0.567 vs 0.564) and better on SciFact dev (0.773 vs 0.759), at about half the cost.
  - The first stage under the reranker is hybrid_linear, not RRF.

### Test results and what they say

The full table is `results/tables/retrieval.md`.

- **Hybrid linear fusion beats both single retrievers on all three benchmarks.** RRF is consistently below linear fusion: LitSearch 0.502 vs 0.510, SciFact 0.700 vs 0.727, SciDocs 0.196 vs 0.205. RRF throws away score margins, and our BM25 and dense scores are informative after normalization.
- **The cross-encoder helps the two relevance benchmarks and hurts SciDocs.** LitSearch rises 0.510 → 0.535, SciFact 0.727 → 0.752, and SciDocs falls 0.205 → 0.191. SciDocs labels are citation and co-view links rather than topical relevance, so a relevance reranker optimizes the wrong target. Rerankers are a per-workload decision, not a universal win.
- **The reranker costs 94 ms per query** on the GPU (mean, top 20, idle machine). That is about 4x the latency of hybrid retrieval.

### Vespa BM25 vs Elasticsearch BM25

This was a negative result we did not expect.

With both engines holding the same 1.14M documents:

| engine | LitSearch test nDCG@10 | LitSearch test R@100 | SciFact test nDCG@10 |
|---|---:|---:|---:|
| Elasticsearch | 0.435 | 0.784 | 0.665 |
| Vespa | 0.407 | 0.644 | 0.644 |

ES with only the 95k benchmark documents gave 0.444 / 0.797 on LitSearch. So the larger corpus changes IDF only slightly.

Dev ablations on Vespa:

| variant | LitSearch dev R@100 | SciFact dev nDCG@10 |
|---|---:|---:|
| weakAnd (default) | 0.654 | 0.665 |
| exact OR (`type=any`) | 0.707 | 0.627 |
| weakAnd + stopword removal | 0.678 | 0.662 |
| weakAnd `{targetHits:1000}` | 0.654 | 0.665 (identical, so the annotation had no effect in this query form) |
| ES english analyzer | 0.736 | 0.663 |

Interpretation:

- LitSearch queries are long natural-language sentences ("Are there any research papers on ..."). weakAnd's pruning loses deep recall on them. Exact OR recovers about half of the recall gap to ES, but it hurts SciFact, where weakAnd's implicit preference for documents that match many terms helps.
- The rest of the gap is analyzer differences: ES's english analyzer removes stopwords and uses Porter stemming.
- We kept weakAnd because the test numbers had already been reported. The fix would be a per-query-type choice, or a Vespa linguistics configuration that matches ES. That is listed as future work.

## 3. Agent and judge (Phase 2)

- **The agent loop** is decompose (1-3 sub-queries), search, a sufficiency check that can add up to 2 queries, and an answer over at most 10 abstracts with [n] citations. Every LLM call goes through `llm.call`, which logs tokens and estimated cost.
- **Token limits:** the first pilot cut answers off at 700 tokens. The answer limit was raised to 1,200 and the sufficiency check to 400.
- **gemini-2.5-flash thinking:** by default it spent about 760 reasoning tokens even on a two-sentence answer, which made its cost 12x higher. It runs with `reasoning: minimal`, which makes it non-thinking like haiku and Qwen.
- **Second-judge truncation:** deepseek-v4.1-flash returned no JSON on 5 of 108 answers because its reasoning used up 2,500 tokens. The judge now retries at 6,000 tokens and recovers scores from truncated JSON.
- **LitSearch gold matching:** many LitSearch gold papers also exist as arXiv records. Agent dedup by title often keeps the arXiv copy. Matching gold by id gave 27.5% recall in passages; matching by id OR normalized title gives 47.5%. Analysis uses the title match.
- **Blind labeling:** item ids in the human labeling files are hashes, so the config is not visible. Judge scores are stored in a separate file.

### Hidden adaptive thinking in claude-haiku-5-5: the most costly bug

This was found only because the verifier-on grid looked wrong.

**What we saw.** With the verifier loop on, haiku's judge score fell from 4.41 to 3.68, and citation recall barely moved. Recall should be close to 1 after pruning, because only supported sentences are kept. 20 of the 108 verified answers were empty.

**How we found the cause:**

1. Replaying one case (ls0079) step by step showed that the revise call returned an empty string.
2. The raw Responses API output for that call had `status: incomplete`, `incomplete_details: max_output_tokens`, 1,200 output tokens, and an empty message after a reasoning item.
3. haiku-5-5 thinks adaptively by default. The usage block reports `reasoning_tokens: 0` even when it has thought.
4. The same prompt with `reasoning: minimal` produced 291 output tokens for 124 words. With the default it produced 1,215 tokens for 154 words.

**Consequences:**

- In the "off" runs too, 15 of 108 haiku answers had used up the 1,200-token budget, so some were cut off.
- Hidden thinking roughly tripled the output-token cost.
- The verifier loop pruned the empty revision and returned an empty answer.

**Fixes:**

1. All generator models now run with `reasoning: minimal`. gemini-2.5-flash already did, for the same reason.
2. The client detects `incomplete` responses with empty text, logs the call it paid for, and retries once with 2.5x the token budget.
3. The verifier loop never returns an empty answer. If the revision is empty, it prunes the first draft instead. If nothing can be verified, it says so explicitly.

**Effect on the numbers.** The haiku agent went from judge 4.45 to 4.65 and from $0.00108 to $0.00089 per query. All haiku, sonnet and verify-on runs were redone. The broken runs are kept in `runs/archive_v1_adaptive_thinking/`.

**Lesson.** A token count that does not match the visible text is a signal in itself. Track output words per output token per model, not only `reasoning_tokens`.

## 4. Verifier (Phase 3)

- **Thresholds are tuned on SciFact train claims and reported on dev**, because test labels are not public. SciFact has no "partial" label, so the main metric is binary, with partial counted as not supported.
- **Cascade band:** NLI decides alone when p(entail) <= 0.02 or >= 0.99. On train, those cases are 69% of pairs at 91% accuracy. The rest go to gemini-2.5-flash-lite.
- **The CPU fallback for the NLI model segfaulted** on Windows. The verifier validation sample is therefore built on the GPU after the grid run.
- **ALCE metrics with a 512-token NLI model:** concat(citations) does not fit, so phi(concat) is approximated as any(phi(c_i)) OR phi(concatenation with each abstract cut to 120 words).

### Verifier: what the measurements changed

- **Partial-support label.** SciFact has none, so verifier metrics on SciFact are binary. The agent loop uses three labels: "partially" sentences are re-searched and then dropped if still not supported.
- **Re-search + revise vs delete.** Re-searching and revising cost 2x the API spend of plain deletion ($0.00202 vs $0.00113 per query on hybrid/haiku). It bought +0.03 judge and +0.02 citation recall, and lost 0.02 citation precision. If we re-ran this, we would default to delete-only.
- **The verifier is the main error source.**
  - gpt-5-mini classified 160 flagged sentences, and 62% were cases where the cited abstract does support the sentence.
  - Two patterns dominate:
    1. Meta statements about the abstracts ("none of the abstracts compare ...").
    2. Sentences whose parts come from different citations. Each (sentence, abstract) pair fails alone, and our 512-token concat approximation truncates the combination.
  - Consequence: pruning removes correct content, and the judge's completeness score drops by 0.3-0.5. In the MCP demo, one recency question returned "could not verify any statement".
  - The fix we would try next is claim decomposition before verification (split a sentence into atomic claims, each checked against its own citation) plus a meta-statement filter. Not done here.
- **A local 7B model verifies better than the cheap API model.** Measured after the grid on SciFact dev: the NLI → Qwen2.5-7B cascade reached F1 0.842, against 0.794 for NLI → flash-lite, at $0 API cost.

## 5. Router (Phase 4)

### Grid design

- **20 configs × 108 questions**, every answer judged by gpt-5-mini and checked by the citation checker:
  - {bm25, hybrid, rerank} × {local, haiku, flash} × verifier {off, on}.
  - sonnet on rerank, off and on, as the premium tier.
- **Cost accounting.** Cost per answer = API list price on logged tokens (cache-proof) + GPU seconds × $0.30/h. GPU seconds include:
  - local LLM time: each call's latency divided by the average number of in-flight local requests;
  - per-search embed/rerank cost measured on an idle GPU (10 ms / 94 ms);
  - NLI time per verifier call (17.2 ms).

### What went wrong while running it

1. **The first grid run was too slow.** 8 sequential API calls per query, and about 17 minutes per (retrieval, LLM) pair. Restarted with 12 workers.
2. **A KeyError on an empty draft killed the whole process.** Fixed, and failures are now isolated per query.
3. **Hidden adaptive thinking** (section 3) made 20% of the verified haiku answers empty. All affected runs were redone.
4. **vLLM's GPU reservation counted against Windows commit memory.** The pagefile grew to 32 GB and disk free fell to 1 GB, twice. The grid was reordered: API models first with vLLM stopped, then the local model. Regenerable project files were deleted to keep the run alive (DECISIONS.md lists each).

### Results and interpretation

- **A ceiling effect.** At pass = judge >= 4, haiku passes 99% at $0.00089 per query. Beating "always the best config" is therefore trivial. So the router is compared with the upper hull of random mixtures of any two fixed configs, chosen with hindsight, which is a strict baseline.
- **The router matches that hull at the high-pass end** (p\*=0.9: 0.900 vs 0.908; p\*=0.99: 0.996 vs 0.991) **and falls below it at lower costs.**
- **Why.** Held-out AUC for predicting per-config pass from query features is 0.42-0.63. The question text does not say whether Qwen-7B will handle it.
- **A stricter bar or a citation criterion does not change the conclusion** (bar 5: 0.622 vs hull 0.658; trust: 0.759 vs 0.810).
- **Escalation routing.** A post-generation signal (the local draft's verifier-measured citation recall) predicts better (AUC 0.69). But at these prices verifying the draft costs about as much as calling haiku, so escalation is dominated by always-haiku.
- **Takeaway for a product.** At current prices, a cheap API model with hybrid retrieval is the default. Spend extra only on a verifier step whose value is measured on citations, not on the judge's overall score. Route only where a strong model is both much pricier and measurably better.

## 6. Serving and operations (Phase 5)

### Load test

- Two levels: vespa-fbench inside the container (engine) and an open-loop client against the FastAPI service (API).
- **Open loop matters.** A closed-loop client would hide the queueing that shows up as latency at 80 QPS for hybrid and at 12 QPS for rerank.
- **Bottlenecks**, decomposed from server-side stage timings:
  - **BM25:** the engine. About 290 QPS saturation on one content node.
  - **Hybrid:** query embedding behind a single GPU lock in one Python worker (embed 15 → 451 ms at 80 QPS while Vespa stayed at about 50 ms).
  - **Rerank:** the cross-encoder, which caps throughput at about 9 QPS.
- **Next steps:** micro-batching of embed/rerank across requests, and multiple workers.

### Other components

- **The API runs on the host, not in compose.** A CUDA + torch image would have needed about 10 GB of disk we no longer had. `scripts/serve.sh` starts compose services and the API with one command.
- **Incremental indexing.** /document/v1 PUTs into the live index. Feed-to-searchable was 11.6 ms p50. A second run found nothing new, so the state file works.
- **Monitoring.** One small issue found: an invalid `method` returns HTTP 500 instead of 4xx. It is logged in the failed-request log, but it should be a validation error.
- **Interleaving A/B.** We validated the simulated user against qrels where they exist: 70-76% per-query agreement with the nDCG direction, and the same winner as offline nDCG. On the agent questions over arXiv, no significant difference was found at n=108.

## 7. MCP (Phase 6)

- **mcp 2.x renamed FastMCP to MCPServer.** The first import failed; switched to `mcp.server.mcpserver.MCPServer`.
- **The server is a thin HTTP client of the API**, so Claude Code or Cursor get the same router, verifier and metrics as any other client.
- **Tested over stdio with the official client** (`scripts/test_mcp.py`).

## 8. What we would do next

1. **Claim-level verification:** atomic claim splitting plus multi-citation support, and a meta-statement filter. This is the main error source found.
2. **Switch the loop's verifier** to the NLI → local Qwen cascade (F1 0.84 vs 0.79, $0) and the strategy to delete-only.
3. **Get human labels** for the 60 judge items and the 80 verifier pairs, and replace the interim agreement numbers.
4. **Routing on retrieval-time signals:** score margins, the number of distinct relevant abstracts, and sub-query count, instead of question text only. Evaluate against the fixed-config hull again.
5. **Serving:** micro-batched embedding and rerank; Vespa-side embedder; Vespa BM25 linguistics tuned to match the ES analyzer on long queries.

## 6. Process mistakes

- **Killing processes by command-line pattern** (`*tune_dev2*`) also matched the bash monitor loops whose arguments contained that log name. No experiment was affected, but the pattern was too broad.
- **The first grid run used 6 workers and an LLM concurrency of 8.** About 8 sequential API calls per query made it about 17 minutes per (retrieval, model) pair. It was restarted with 12 workers and a concurrency of 16. Finished rows and cached LLM calls were reused.
