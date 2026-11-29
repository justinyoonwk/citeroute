| config | n | judge overall [95% CI] | pass@4 | grounded | citation | complete | lit gold in passages | lit gold cited | API $/query | p50 latency s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid_linear__claude-haiku-5-5 | 108 | 4.454 [4.315, 4.593] | 0.907 | 4.657 | 3.806 | 4.398 | 0.475 | 0.442 | 0.00108 | 13.44 |

By question type (judge overall, primary judge):

| config | lookup | comparison | recent | multihop |
|---|---:|---:|---:|---:|
| hybrid_linear__claude-haiku-5-5 | 4.486 | 4.25 | 4.583 | 4.333 |
