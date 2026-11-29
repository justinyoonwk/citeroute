# Decisions log

One line per decision: date | phase | decision | reason.

- 2026-11-29 | P0 | Letsur auth uses `Authorization: Bearer` | both it and `cf-aig-authorization` returned 200; Bearer is the documented first choice.
- 2026-11-29 | P0 | Cost source = Letsur `/v1/models` pricing field (assumed USD) | Letsur exposes prices; they equal OpenRouter list prices for every model listed on both, checked on a sample of 11.
- 2026-11-29 | P0 | arXiv metadata from HF mirror `librarian-bots/arxiv-metadata-snapshot` instead of Kaggle | no Kaggle credentials on this machine; the mirror is the same Kaggle dump (CC0), updated weekly, latest 2026-10-27.
- 2026-11-29 | P0 | One Vespa schema with a `source` field (arxiv, litsearch, scidocs, scifact) | benchmark qrels refer to their own corpora; filtering by source keeps qrels valid while one deployment serves everything.
- 2026-11-29 | P0 | Generators: local Qwen2.5-7B-Instruct-AWQ, claude-haiku-5-5, gemini-2.5-flash; judge: gpt-5-mini; second judge: deepseek-v4.1-flash-1017 | judge family (GPT) differs from all generator families; the second judge is a fourth family, which allows judge-judge agreement without self-preference.
- 2026-11-29 | P0 | vLLM pinned to v0.10.1.1 image | nightly images are built for CUDA 13.5; the host driver supports CUDA 12.8.
- 2026-11-29 | P0 | Long jobs with nohup + log files instead of tmux | Windows host without tmux.
