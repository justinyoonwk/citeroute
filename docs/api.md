# LLM API notes (checked 2026-11-29, Phase 0)

All calls go through `src/citeroute/llm.py`. Secrets come from `.env` (gitignored) and are never logged.

## Letsur gateway (primary)

| item | result |
|---|---|
| endpoint | `LETSUR_GATEWAY_URL` (a Cloudflare AI Gateway URL ending in `/v1/responses`) |
| auth | `Authorization: Bearer $AI_GATEWAY_TOKEN` works. `cf-aig-authorization: Bearer ...` also works (both tested, HTTP 200). The client uses `Authorization`. `LETSUR_API_KEY` is empty and unused. |
| request format | OpenAI Responses API: `{"model", "input", "instructions" (system), "max_output_tokens", "temperature", "reasoning": {"effort"}}` |
| response format | `output[]` items of `type: "message"` with `content[]` of `type: "output_text"`. Reasoning models also return reasoning items, which the client skips. |
| token usage | Returned in `usage.input_tokens`, `usage.output_tokens`, and `usage.output_tokens_details.reasoning_tokens`. Reasoning tokens are counted inside `output_tokens`. |
| model list | `GET <base>/v1/models` returns 145 models (`data/letsur_models.json`, not committed). 130 of them have token pricing. |
| pricing | Each model entry has `pricing.usage[]` with per-token `amount` for `token_input` and `token_output`. The currency field says `"unit"`. We assume USD per token. Snapshot: `config/prices_letsur.json`. |

### Price cross-check

The Letsur per-token prices equal the OpenRouter public prices (`https://openrouter.ai/api/v1/models`, `pricing` field) for every model listed on both. One exception: `deepseek-v4.1-flash-1017` is 0.14/0.56 on Letsur vs 0.15/0.60 on OpenRouter.

Sample (USD per 1M tokens, input/output):

| model | Letsur | OpenRouter |
|---|---|---|
| gpt-5-mini | 0.25 / 2.00 | 0.25 / 2.00 |
| gpt-5-nano | 0.05 / 0.40 | 0.05 / 0.40 |
| gemini-2.5-flash-lite | 0.10 / 0.40 | 0.10 / 0.40 |
| gemini-2.5-flash | 0.30 / 2.50 | 0.30 / 2.50 |
| gpt-4.1-mini | 0.40 / 1.60 | 0.40 / 1.60 |
| claude-haiku-5-5 | 0.10 / 0.50 | not listed |
| claude-sonnet-5-5 | 2.00 / 10.00 | not listed |

The project uses the Letsur price list as the cost source. `claude-haiku-5-5` and `claude-sonnet-5-5` are not on OpenRouter, so their prices could not be cross-checked. Our cost numbers are estimates from logged token counts times these list prices, not invoices.

### Probe results (one short prompt each, `scripts/probe_models.py`)

| model | latency | reasoning tokens on a 1-word answer | note |
|---|---|---|---|
| gemini-2.5-flash-lite | 1.2 s | 0 | |
| claude-haiku-5-5 | 1.6 s | 0 | |
| claude-sonnet-5-5 | 1.4 s | 0 | |
| gpt-4o-mini | 1.7 s | 0 | |
| deepseek-v4.1-flash-1017 | 0.8 s | 14 | |
| gemini-3.1-flash-lite | 2.8 s | 0 | |
| glm-5.3-flash | 2.8 s | 45 | |
| qwen3.7-flash | 2.6 s | 159 | thinking by default |
| gpt-5-nano | 3.7 s | 64 | needs `reasoning.effort` |
| gpt-5-mini | 4.7 s | 64 | `temperature` must be omitted; `reasoning: minimal` works |
| solar-mini-4-5-preview | 8.8 s | 0 | slow |
| gpt-6-luna | 11.3 s | 0 | slow |
| qwen3.5-flash | 7.7 s | - | printed its thinking into the answer text |

## Local models (free, not counted in the budget)

The local LLM is vLLM (OpenAI chat-completions API) in Docker at `http://localhost:8000/v1`. In code it is named `local/<served-name>`. The client logs its tokens with cost 0 and keeps latency as a proxy for GPU time.

## OpenRouter (backup only)

Used only if a needed model is missing on Letsur or Letsur is down for more than 30 minutes. Model names are written `openrouter/<id>`. Any use is recorded in DECISIONS.md, and its cost counts toward the same budget.

## Client behaviour

- **Cache:** `cache/llm.sqlite`, keyed by sha256 of (model, system, user, max_tokens, temperature, reasoning). Cache hits are logged with cost 0 and `cached: true`.
- **Retry:** exponential backoff on 429, 5xx, timeouts and connection errors. 400, 401, 403 and 404 fail fast.
- **Concurrency:** a semaphore, `LLM_CONCURRENCY` (default 8).
- **Budget guard:** paid calls raise `BudgetExceeded` once logged spend reaches $27, which is 90% of $30.
- **Cost report:** `python scripts/cost_report.py [--markdown]`. Spend is split by phase (the prefix of `tag`, e.g. `p2.agent` goes under p2) and by model.
