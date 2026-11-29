| phase | API cost (USD) | allocation | paid calls | cache hits |
|---|---:|---:|---:|---:|
| P0 API probes | 0.00 | 0.0 | 5 | 1 |
| P2 agent + judges | 1.08 | 8.0 | 1642 | 5 |
| P3 verifier | 0.02 | 5.0 | 339 | 140 |
| P4 router grid | 2.92 | 11.0 | 6085 | 5622 |
| **total** | **4.03** | 30 (budget) | 8071 | 5768 |

| model | API cost (USD) | paid calls | input tokens | output tokens |
|---|---:|---:|---:|---:|
| gpt-5-mini | 1.870 | 1225 | 3,558,677 | 490,151 |
| claude-haiku-5-5 | 0.938 | 1774 | 5,123,804 | 851,653 |
| deepseek-v4.1-flash-1017 | 0.389 | 336 | 892,042 | 471,115 |
| claude-sonnet-5-5 | 0.364 | 48 | 107,540 | 14,924 |
| gemini-2.5-flash-lite | 0.289 | 4130 | 2,251,402 | 160,415 |
| gemini-2.5-flash | 0.181 | 233 | 313,249 | 34,966 |
| local/qwen2.5-7b | 0.000 | 325 | 300,709 | 23,951 |

Cost = logged tokens x Letsur list price (config/prices_letsur.json); local vLLM calls are $0. Cache hits cost nothing and are counted separately.
