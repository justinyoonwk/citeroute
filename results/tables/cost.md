| phase | API cost (USD) | allocation | paid calls | cache hits |
|---|---:|---:|---:|---:|
| P0 API probes | 0.00 | 0.0 | 5 | 1 |
| P2 agent + judges | 1.08 | 8.0 | 1642 | 5 |
| P3 verifier | 0.16 | 5.0 | 894 | 301 |
| P4 router grid | 9.04 | 11.0 | 12469 | 11658 |
| P5 interleaving A/B | 0.09 | 3.0 | 946 | 0 |
| P5/P6 serving demo calls | 0.00 | - | 10 | 45 |
| **total** | **10.37** | 30 (budget) | 15966 | 12010 |

| model | API cost (USD) | paid calls | input tokens | output tokens |
|---|---:|---:|---:|---:|
| gpt-5-mini | 3.917 | 2596 | 7,396,683 | 1,034,114 |
| claude-sonnet-5-5 | 3.609 | 471 | 1,242,703 | 112,349 |
| claude-haiku-5-5 | 0.940 | 1778 | 5,135,216 | 853,380 |
| gemini-2.5-flash | 0.899 | 947 | 1,497,597 | 179,921 |
| gemini-2.5-flash-lite | 0.619 | 8447 | 4,916,558 | 318,776 |
| deepseek-v4.1-flash-1017 | 0.389 | 336 | 892,042 | 471,115 |
| local/qwen2.5-7b | 0.000 | 1391 | 2,057,184 | 125,142 |

Cost = logged tokens x Letsur list price (config/prices_letsur.json); local vLLM calls are $0. Cache hits cost nothing and are counted separately.
