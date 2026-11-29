# Decisions log

One line per decision: date | phase | decision | reason.

- 2026-11-29 | P0 | Letsur auth uses `Authorization: Bearer` | both it and `cf-aig-authorization` returned 200; Bearer is the documented first choice.
- 2026-11-29 | P0 | Cost source = Letsur `/v1/models` pricing field (assumed USD) | Letsur exposes prices; they equal OpenRouter list prices for every model listed on both, checked on a sample of 11.
- 2026-11-29 | P0 | arXiv metadata from HF mirror `librarian-bots/arxiv-metadata-snapshot` instead of Kaggle | no Kaggle credentials on this machine; the mirror is the same Kaggle dump (CC0), updated weekly, latest 2026-10-27.
- 2026-11-29 | P0 | One Vespa schema with a `source` field (arxiv, litsearch, scidocs, scifact) | benchmark qrels refer to their own corpora; filtering by source keeps qrels valid while one deployment serves everything.
- 2026-11-29 | P0 | Generators: local Qwen2.5-7B-Instruct-AWQ, claude-haiku-5-5, gemini-2.5-flash; judge: gpt-5-mini; second judge: deepseek-v4.1-flash-1017 | judge family (GPT) differs from all generator families; the second judge is a fourth family, which allows judge-judge agreement without self-preference.
- 2026-11-29 | P0 | vLLM pinned to v0.10.1.1 image | nightly images are built for CUDA 13.5; the host driver supports CUDA 12.8.
- 2026-11-29 | P0 | Long jobs with nohup + log files instead of tmux | Windows host without tmux.
- 2026-11-29 | P1 | Vespa queries go to 127.0.0.1, not localhost | on this Windows host, Python POSTs to `localhost` paid ~45 ms extra per request (55 ms vs 12 ms measured). That would have polluted every latency number.
- 2026-11-29 | P1 | arXiv corpus = all 1,040,522 cs.* papers (no year cut) | the plan's 1M cut-off was a memory guard. Vespa holds 1.14M docs at 5.4 GB RSS, so no cut was needed.
- 2026-11-29 | P1 | hybrid_linear weight wl=0.3 | dev mean nDCG@10 over LitSearch and SciFact: 0.2 gives 0.6507, 0.3 gives 0.6506 (tie), 0.5 gives 0.6408. 0.3 was already the schema default.
- 2026-11-29 | P1 | Reranker = BAAI/bge-reranker-v2-m3 | LitSearch dev on hybrid_rrf: v2-m3 0.560, bge-reranker-base 0.513, ms-marco-MiniLM 0.487. SciFact dev: 0.757 / 0.746 / 0.722.
- 2026-11-29 | P2 | gemini-2.5-flash runs with reasoning effort "minimal" | its default thinking used ~760 reasoning tokens on a 2-sentence answer ($0.0020 vs $0.00016). This makes it a non-thinking model, which matches haiku and Qwen.
- 2026-11-29 | P3 | Verifier thresholds tuned on SciFact train and reported on SciFact dev | SciFact test labels are not public. Tuning on train keeps dev clean.
- 2026-11-29 | P1 | Rerank = bge-reranker-v2-m3 on top of hybrid_linear, top-20 | LitSearch dev nDCG@10: top-20 0.567, top-50 0.564, top-100 0.564. SciFact dev top-20 0.773. Top-20 matches top-50 at about half the rerank latency (157 vs 293 ms p50 under load).
- 2026-11-29 | P1 | Strip '*' and ':' from query text before Vespa userQuery() | the first final run crashed on a SciDocs query with '*' (prefix syntax). 251 of 1,000 SciDocs test queries contain ':', which Vespa reads as field:term syntax. All final numbers were rerun with the cleaned text. ES gets the raw text (its multi_match does not parse syntax).
- 2026-11-29 | P1 | Kept Vespa bm25 = weakAnd (not exact OR) and report the ES gap as a finding | full corpus (1.14M docs in both engines), LitSearch test: ES 0.435 / R@100 0.784, Vespa weakAnd 0.407 / 0.644. Dev ablation: exact OR R@100 0.707 (closes half the gap) but SciFact dev nDCG@10 falls 0.665 -> 0.627. Stopword removal: R@100 0.654 -> 0.678. weakAnd {targetHits:1000} had no effect. The test numbers were already reported, so the config was not changed afterwards.
- 2026-11-29 | process | Never kill by a command-line pattern that also appears in the shell running the kill. A pattern match on 'run_grid' killed the tool's own shell before the code edits ran. Kill python.exe by PID after listing.
- 2026-11-29 | ops | Disk hit 181 MB free during the grid (Docker VHD 33 to 52.6 GB: the vLLM v0.10.1.1 image is 31 GB uncompressed; pagefile 29 GB). Deleted only project downloads that can be re-fetched: raw arXiv parquet (2.7 GB, already processed), raw LitSearch corpus parquet, 3 unused HF models. Back to 5.9 GB free. Plan: compact the VHD after the grid.
