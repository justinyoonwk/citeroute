| config | n | judge overall [95% CI] | pass@4 | grounded | citation | complete | lit gold in passages | lit gold cited | API $/query | p50 latency s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid_linear__claude-haiku-5-5 | 108 | 4.454 [4.315, 4.593] | 0.907 | 4.657 | 3.806 | 4.398 | 0.475 | 0.442 | 0.00108 | 13.44 |
| hybrid_linear__local_qwen2.5-7b | 108 | 3.25 [3.028, 3.472] | 0.509 | 3.676 | 2.63 | 3.148 | 0.417 | 0.267 | 0.00000 | 3.42 |

By question type (judge overall, primary judge):

| config | lookup | comparison | recent | multihop |
|---|---:|---:|---:|---:|
| hybrid_linear__claude-haiku-5-5 | 4.486 | 4.25 | 4.583 | 4.333 |
| hybrid_linear__local_qwen2.5-7b | 3.153 | 4.0 | 3.917 | 2.417 |
