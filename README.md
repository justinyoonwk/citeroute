# CiteRoute

CiteRoute는 학술 논문 검색, citation 검증 답변, 비용 기반 라우팅을 한 시스템으로 묶은 프로젝트입니다. RTX 3090 한 장과 유료 API 예산 $30으로 각 구성 요소를 측정했고, 실제로 쓴 API 비용은 **$10.37**입니다.

114만 편의 과학 논문 초록을 대상으로 다음 세 질문에 답합니다.

1. 연구 질문에 대해 citation이 실제로 뒷받침되는 답을 내는 검색, LLM, 검증 조합은 무엇인가?
2. 검증에는 비용이 얼마나 드는가?
3. 품질 기준을 넘는 가장 싼 조합을 router가 질의마다 고를 수 있는가?

아래 수치는 모두 `scripts/`의 스크립트가 만들었고 `results/`에 저장되어 있습니다.

- 실패한 시도와 바꾼 이유는 `IMPLEMENTATION.md`에 있습니다.
- 아키텍처, 시행착오, 결과를 하나로 묶은 상세 문서는 [`docs/REPORT.md`](docs/REPORT.md)입니다.
- 사람이 검증하지 않은 수치는 본문에 그렇게 표시했습니다.

## 구성

```
질문 ─► router (질의별, 질의 임베딩 + feature에 대한 logistic)
          │ retrieval × LLM × verifier 선택
          ▼
   research agent: 질의 분해 → 검색(최대 2라운드) → [n] citation을 단 답변
      │                 │
      │                 └─ Vespa, 114만 문서: BM25 | dense HNSW | hybrid linear/RRF | + bge-reranker-v2-m3
      ▼
   citation verifier: 문장마다, 그 문장이 인용한 초록마다 검사
      NLI (DeBERTa-v3-large) ─(0.02 < p < 0.99)─► LLM → 재검색과 1회 수정 → 근거 없는 문장 삭제
      ▼
   FastAPI (/search, /answer) ─► Prometheus/Grafana · 실패 요청 로그 · MCP 서버 (search_papers, verified_answer)
```

| 구성 요소 | 구현 |
|---|---|
| corpus | arXiv cs.* 초록 1,040,522편(2026-10-27 기준 CC0 메타데이터 스냅샷)과 LitSearch(6.4만), SciDocs(2.6만), SciFact(5천) corpus를 Vespa schema 하나에 `source` 필드로 구분해 넣음 |
| 검색 | Vespa 8.788 rank profile 네 가지(bm25, dense, hybrid_linear, hybrid_rrf), 외부 cross-encoder rerank, 비교 기준으로 Elasticsearch 8.15 BM25 |
| 생성 모델 | Qwen2.5-7B-Instruct-AWQ(vLLM 로컬), claude-haiku-5-5, gemini-2.5-flash, claude-sonnet-5-5. 모두 thinking 없이 실행(이유는 IMPLEMENTATION.md 3장) |
| judge | gpt-5-mini(주 judge, 모든 생성 모델과 다른 계열), deepseek-v4.1-flash(두 번째 judge) |
| verifier | NLI DeBERTa-v3-large, gemini-2.5-flash-lite 또는 로컬 Qwen, 그리고 NLI 다음에 LLM을 부르는 cascade |
| 서빙 | FastAPI, Prometheus와 Grafana(패널 10개), arXiv 증분 색인, 부하 테스트, interleaving A/B, MCP 서버 |

## 결과

### 1. 검색

설정은 모두 dev에서만 정했고, 아래는 test split 결과입니다.

- 지표는 nDCG@10이고 괄호 안은 bootstrap 95% 신뢰구간입니다.
- 지연은 LitSearch test 질의를 클라이언트 하나가 순차로 보내며 GPU가 유휴일 때 쟀습니다.
- 검색에는 API 비용이 들지 않습니다.

| 방법 | LitSearch (419개) | SciFact (300개) | SciDocs (1000개) | p50 / p95 ms | GPU |
|---|---|---|---|---|---|
| Elasticsearch BM25 (Vespa와 같은 114만 문서) | 0.435 [0.394, 0.476] | 0.665 [0.622, 0.712] | 0.162 | 12.7 / 18.4 | - |
| Vespa BM25 (weakAnd) | 0.407 [0.369, 0.447] | 0.644 [0.600, 0.691] | 0.159 | 19.4 / 33.9 | - |
| Vespa dense (bge-small, HNSW) | 0.388 [0.348, 0.427] | 0.704 [0.659, 0.747] | 0.197 | 17.9 / 21.6 | 임베딩 |
| Vespa hybrid RRF | 0.502 [0.461, 0.541] | 0.700 [0.657, 0.744] | 0.196 | 36.3 / 51.0 | 임베딩 |
| Vespa hybrid linear | 0.510 [0.467, 0.551] | 0.727 [0.686, 0.767] | **0.205** | 36.6 / 49.8 | 임베딩 |
| hybrid linear + bge-reranker-v2-m3 (상위 20개) | **0.535** [0.494, 0.576] | **0.752** [0.712, 0.795] | 0.191 | 153.7 / 184.8 | 임베딩 + rerank |

R@100과 MRR은 `results/tables/retrieval.md`에 있습니다.

- **Hybrid linear 결합은 세 벤치마크 모두에서 단일 검색기보다 좋았습니다.** RRF는 세 곳 모두 linear 결합보다 낮았습니다.
- **reranker는 LitSearch와 SciFact에서 nDCG@10을 0.025 올리고, p50 지연을 약 117ms 늘렸습니다.** SciDocs에서는 오히려 낮췄는데, SciDocs 라벨이 주제 관련성이 아니라 인용 관계이기 때문입니다.
- **같은 corpus에서도 Vespa BM25가 Elasticsearch BM25보다 낮았습니다.**
  - 차이는 긴 자연어 질의의 깊은 recall에서 가장 컸습니다(LitSearch R@100 0.644 대 0.784).
  - dev ablation으로 원인을 weakAnd의 후보 가지치기와 analyzer 차이로 좁혔습니다. exact OR로 바꾸면 차이의 절반을 메우지만, SciFact nDCG@10이 0.04 떨어집니다.
  - BM25 속도도 ES가 빨랐습니다(연속 측정에서 p50 13~15ms 대 19.6ms).
  - 튜닝으로 숨기지 않고 발견 사항으로 보고합니다.

### 2. Research agent와 LLM judge

**평가셋**(108문항, dev/test 고정 분할):

- LitSearch 질의 60개
- 연구 질문 48개: lookup, comparison, recent, multi-hop 유형별 12개. 이 프로젝트용으로 직접 작성했습니다(`config/research_questions.csv`).

**채점**: judge가 relevance, groundedness, citation quality, completeness, overall을 1~5점으로 매깁니다. overall이 4점 이상이면 통과로 봅니다.

| 생성 모델 (hybrid 검색) | judge overall [95% CI] | 통과율 | groundedness | LitSearch 정답 논문 인용률 | API $/질의 |
|---|---|---:|---:|---:|---:|
| claude-haiku-5-5 | 4.65 [4.55, 4.74] | 0.99 | 4.88 | 0.45 | 0.00089 |
| gemini-2.5-flash | 4.51 [4.36, 4.65] | 0.89 | - | - | 0.00192 |
| claude-sonnet-5-5 (rerank) | 4.62 [4.49, 4.74] | 0.93 | - | - | 0.01525 |
| Qwen2.5-7B-AWQ (로컬) | 3.25 [3.03, 3.47] | 0.51 | 3.68 | 0.27 | 0 (GPU 1.8초) |

**judge 검증**(사람 라벨 없이 judge 간 일치도로 확인): 네 번째 계열인 두 번째 judge가 Phase 2 답변 216개를 모두 다시 채점했습니다. overall 기준 일치도는 다음과 같습니다.

- Spearman 0.645
- quadratic kappa 0.708
- 통과/불통과 kappa 0.578

다시 계산하려면 `make judge-agreement`(또는 `python scripts/judge_agreement.py`)를 실행합니다.

### 3. Citation verifier

**SciFact dev**(claim과 초록 쌍 340개, 임계값은 SciFact train으로 정함, 양성 클래스는 supported):

| verifier | precision | recall | F1 | LLM 호출 | API $ |
|---|---:|---:|---:|---:|---:|
| NLI만 (DeBERTa-v3-large) | 0.80 | 0.79 | 0.80 | 0 | 0 |
| gemini-2.5-flash-lite만 | 0.92 | 0.66 | 0.77 | 340 | 0.0204 |
| NLI → flash-lite cascade (grid에서 사용) | 0.90 | 0.71 | 0.79 | 111 (33%) | 0.0067 |
| Qwen2.5-7B만 (로컬) | 0.90 | 0.76 | 0.82 | 340 | 0 |
| **NLI → Qwen2.5-7B cascade** | **0.90** | **0.79** | **0.84** | 111 | 0 |

- cascade는 확신이 낮은 3분의 1만 LLM에 보내고도 LLM의 precision을 대부분 유지합니다.
- 로컬 7B 모델이 저가 API 모델보다 나은 verifier였습니다. 이 결과는 grid가 이미 flash-lite로 돌아간 뒤에 측정했습니다.

**agent loop 안에서의 효과**(108문항, 같은 질의를 verifier off와 on으로 비교, citation P/R은 cascade verifier로 잰 ALCE 방식):

| 검색 / LLM | judge off → on | citation precision off → on | citation recall off → on | 문장 수 | 추가 API $/질의 |
|---|---|---|---|---|---:|
| hybrid / haiku | 4.65 → 4.53 (p=0.13) | 0.73 → 0.87 | 0.63 → 0.86 | 6.2 → 5.1 | 0.0011 |
| rerank / sonnet | 4.62 → 4.55 (p=0.27) | 0.82 → 0.96 | 0.66 → 0.92 | 9.4 → 7.2 | 0.0151 |
| hybrid / 로컬 Qwen | 3.25 → 3.32 (p=0.51) | 0.69 → 0.79 | 0.57 → 0.87 | 5.0 → 3.2 | 0.0005 |

조합 10개 전체는 `results/tables/verifier_loop.md`에 있고, citation P/R 변화는 모두 p < 0.01입니다.

- loop는 모든 조합에서 citation precision과 recall을 올렸습니다.
- judge 점수는 조금 내려갔습니다. 답변당 1~2문장이 지워져 completeness가 떨어지기 때문입니다.
- 가지치기와 측정에 같은 계열의 verifier를 쓰므로, citation 개선 폭은 낙관적인 값입니다.

**전략 비교**(hybrid / haiku):

| 전략 | judge | citation precision | citation recall | API $/질의 |
|---|---:|---:|---:|---:|
| off | 4.65 | 0.73 | 0.63 | 0.00089 |
| 근거 없는 문장 삭제만 | 4.50 | 0.89 | 0.84 | 0.00113 |
| 재검색과 수정 후 삭제 | 4.53 | 0.87 | 0.86 | 0.00202 |

재검색과 수정은 비용이 2배인데, 삭제만 하는 것보다 나아진 점이 거의 없었습니다.

**실패 유형**: loop 전에 걸러진 문장 160개(4개 config)를 gpt-5-mini로 분류했습니다. 사람이 확인하지 않은 LLM 분류입니다.

| 유형 | 비율 |
|---|---:|
| verifier 오판 (인용한 초록이 실제로는 문장을 뒷받침함) | **62%** |
| 검색된 어느 초록에도 근거 없음 | 16% |
| 엉뚱한 문서 인용 | 10% |
| 과잉 일반화 | 9% |
| 수치 왜곡 | 0.6% |

가장 큰 오류원은 생성 모델이 아니라 verifier였습니다. 두 가지 패턴이 대부분입니다.

- 초록들 자체에 대해 말하는 문장(예: "어느 초록도 X를 비교하지 않는다")
- 여러 인용을 합쳐야 성립하는 문장(예: "T5-XXL에서 2~3배 [3], Chinchilla에서 2~2.5배 [4]")

문장과 초록을 한 쌍씩 검사하는 방식으로는 이런 문장을 검증할 수 없습니다. MCP 데모에서 최신 동향 질문에 "검증할 수 있는 문장이 없다"는 답이 나온 것도 이 때문입니다(`results/mcp_demo.txt`).

### 4. 비용 기반 router

**실험 구성**

- **grid**: 20개 조합 × 108문항이며, 모든 답변을 judge가 채점했습니다.
  - {bm25, hybrid, rerank} × {로컬, haiku, flash} × verifier {off, on}
  - 여기에 sonnet을 rerank와 함께 쓴 조합 2개를 더했습니다.
- **비용**: API 공시 가격에 GPU 시간 × $0.30/h(RTX 3090 대여가 기준)를 더했습니다.
- **조합별 결과**: `results/tables/grid.md`
- **router**: config마다 logistic 모델을 하나씩 학습합니다.
  - 입력: 질의의 bge-small 임베딩(PCA 16차원)과 수작업 feature 10개
  - 선택: P(통과)가 p\* 이상인 config 중 가장 싼 것
- **평가 분할**: 5개를 썼습니다. 고정 dev→test 분할 1개와, 유형별로 층화한 50:50 무작위 분할 4개입니다. 신뢰구간은 분할 간 편차로 계산했습니다.
- **기준선**: 항상 가장 싼 config, 항상 최고 config, 항상 가장 비싼 config, 무작위, 키워드 규칙, oracle을 비교했습니다. 가장 엄격한 기준선은 **아무 두 고정 config를 무작위로 섞었을 때의 최선값**이며, 사후에 골랐습니다.

![router](results/figures/router_pareto_bar4.png)

| 통과 기준 | router 동작점 | 통과율 | 비용 $/질의 | 같은 비용의 최선 고정 config 조합 | oracle |
|---|---|---:|---:|---:|---|
| judge >= 4 | p\*=0.9 | 0.900 | 0.00076 | 0.908 | $0.00027에서 1.000 |
| judge >= 4 | p\*=0.99 | 0.996 | 0.00090 | 0.991 | |
| judge = 5 | p\*=0.5 | 0.622 | 0.00088 | 0.658 | $0.00058에서 0.993 |
| judge >= 4 이면서 citation precision >= 0.8 | p\*=0.99 | 0.759 | 0.0129 | 0.810 | $0.00047에서 1.000 |

**결론: 질문 feature에 기반한 질의별 라우팅은 고정 config 조합보다 낫지 않았습니다.**

- **비교 결과**: 통과율이 높은 구간에서는 조합과 ±0.03 이내로 비슷했고, 비용이 낮은 구간에서는 조합보다 낮았습니다.
- **원인**: 질의 feature로 각 config의 통과 여부를 예측한 held-out AUC가 0.42~0.63으로 우연 수준이었습니다(`results/router/pass_predictability.json`).
- **남은 여지**: oracle은 로컬 모델이 처리할 수 있는 절반의 질의에 로컬 모델을 써서, haiku 비용의 30%로 100% 통과합니다. 하지만 질문 텍스트만으로는 그 절반을 골라낼 수 없습니다.

**escalation 라우팅**: 로컬 Qwen으로 먼저 답을 만들고, verifier가 잰 citation recall이 낮으면 haiku로 넘기는 방식을 로그로 오프라인 시뮬레이션했습니다.

- verifier 신호는 질의 feature보다 로컬 모델의 실패를 더 잘 예측했습니다(AUC 0.69).
- 하지만 초안을 검증하는 데 약 $0.0003이 들어, 초안 비용까지 합치면 haiku를 바로 부르는 것보다 비쌌습니다(통과율 0.93에 $0.00117 대 0.99에 $0.00089).
- 이 가격대에서는 저가 API 모델이 모든 것을 앞섭니다. 라우팅은 강한 모델이 훨씬 비싸면서 실제로 더 좋을 때만 이득입니다.

**함께 측정된 사실**

- sonnet은 haiku 대비 judge 점수가 오르지 않았는데(4.62 대 4.65) 비용은 17배였습니다.
- judge는 citation precision을 거의 반영하지 않습니다. haiku verifier-off 조합은 judge 점수가 가장 높지만 citation precision은 가장 낮습니다. citation을 중시하는 제품이라면 통과 기준에 citation 조건을 명시해야 합니다.

### 5. 서빙과 운영

**부하 테스트**: LLM 호출은 없고, Windows 호스트 하나(Docker Desktop/WSL2)에서 쟀습니다. 결과는 `results/tables/loadtest.md`, `results/figures/loadtest.png`에 있습니다.

- **엔진 수준**(vespa-fbench, 104만 문서 대상 BM25, 상위 10개)
  - 처리량은 16~32 클라이언트에서 약 290 QPS로 포화합니다.
  - p50은 클라이언트 1개에서 33.5ms, 16개에서 51.8ms입니다.
  - p99는 16개에서 131ms, 64개에서 521ms입니다.
- **API 수준**(FastAPI /search, uvicorn worker 1개, open-loop)

  | 방법 | 유지 가능한 QPS | 그때의 p50 / p99 ms | 그 이상 올렸을 때의 병목 |
  |---|---:|---|---|
  | bm25 | 160 (포화 안 함) | 49.5 / 112.9 | Vespa |
  | hybrid linear | 40 | 63.9 / 120.5 | GPU 락 하나에 직렬화된 질의 임베딩 (80 QPS에서 임베딩 15ms → 451ms) |
  | hybrid + rerank | 8 | 247 / 408 | cross-encoder (12 QPS에서 rerank 95ms → 1,700ms, 처리량은 약 9 QPS에서 멈춤) |

  개선하려면 임베딩과 rerank를 요청 사이에서 묶어 처리(batching)하고 API worker를 늘려야 합니다. 검색 엔진은 한계가 아닙니다.

- **증분 색인**(`scripts/incremental_index.py`): arXiv API로 새 cs.* 논문을 가져와 임베딩한 뒤, 재색인이나 재배포 없이 운영 중인 인덱스에 PUT합니다.
  - 2026-11-25까지 게재된 200편이 PUT 후 p50 11.6ms(최대 58.6ms) 만에 검색됐습니다.
  - 두 번째 실행에서는 새 논문이 0편이라, 상태 파일이 제대로 동작함을 확인했습니다.
  - 주기 실행(예: 매시간)을 전제로 만들었고, 스케줄러 등록은 하지 않았습니다.
- **모니터링**: Prometheus가 API와 Vespa를 수집하고, Grafana에 패널 10개짜리 대시보드를 자동 등록합니다.
  - 패널: 요청률, 오류율, 방법별·단계별 지연 p50/p95/p99, 단계·모델별 API 비용, verifier 판정 분포, 사용된 config, Vespa 지표
  - 실패 요청은 payload와 trace를 포함해 `logs/failed_requests.jsonl`에 남깁니다.
  - 트래픽을 보낸 뒤의 스냅샷은 `results/monitoring/snapshot.json`에 있습니다.
- **team-draft interleaving으로 한 offline A/B**: gemini-2.5-flash-lite가 사용자를 대신해 어떤 결과를 열어볼지 고르는 시뮬레이션입니다.

  | 비교 (질의 수) | A 승 : B 승 : 무승부 | sign test p | qrels 기반 nDCG 방향과의 일치율 |
  |---|---|---:|---:|
  | hybrid 대 hybrid+rerank (LitSearch test, 419) | 106 : **184** : 129 | 5e-6 | 70% |
  | bm25 대 hybrid (LitSearch test, 419) | 76 : **219** : 124 | 3e-17 | 76% |
  | hybrid 대 hybrid+rerank (arXiv 대상 agent 평가 질문, 108) | 37 : 35 : 36 | 0.91 | qrels 없음 |

  - LitSearch에서는 시뮬레이션 선호가 offline nDCG와 같은 방향이었습니다.
  - arXiv 대상 agent 질문에서는 n=108로 reranker의 우위가 드러나지 않았습니다.
  - 시뮬레이션 사용자에게도 실제 사용자 같은 위치 편향이 있었습니다(클릭률 1위 0.64, 9위 0.23). team-draft의 무작위화가 이 편향이 비교를 왜곡하지 않게 막아줍니다.
  - 세 번 실행한 비용은 $0.09였습니다.

### 6. MCP 서버

`src/citeroute/mcp/server.py`가 두 도구를 제공합니다.

- `search_papers(query, k, method, year_min)`
- `verified_answer(question, config)`

stdio로 끝에서 끝까지 테스트했습니다(`scripts/test_mcp.py`, 출력은 `results/mcp_demo*.txt`). 등록 방법은 다음과 같습니다.

```
claude mcp add citeroute -- <repo>/.venv/Scripts/python -m citeroute.mcp.server   # :8090에 API가 떠 있어야 함
```

## 비용

| 단계 | API 비용 (USD) | 배분 |
|---|---:|---:|
| P0 API 확인 | 0.00 | - |
| P2 agent 실행과 judge 2종 | 1.08 | 8 |
| P3 verifier (SciFact, 실패 분류, agent 문장 일치도) | 0.16 | 5 |
| P4 grid: 20개 조합 × 108문항, judge 채점 포함 | 9.04 | 11 |
| P5 interleaving A/B | 0.09 | 3 |
| 서빙, MCP 데모 호출 | 0.00 | - |
| **합계** | **10.37** | 30 |

- **버려진 비용**: 약 $1.8은 숨은 thinking 버그 때문에 나중에 버린 실행에 들었습니다(IMPLEMENTATION.md 3장). 결과는 지우지 않고 보관했습니다.
- **가장 큰 항목**:
  - judge인 gpt-5-mini: 호출 2,596회에 $3.92
  - sonnet 상위 조합: 2개 조합 × 108문항에 $3.61
  - haiku는 전체를 합쳐 $0.94였습니다.
  - 모델별 비용은 `results/tables/cost.md`에 있습니다.
- **비용 산정 방식**: 기록된 토큰 수에 Letsur 공시 가격을 곱한 추정치이며, 청구서가 아닙니다. 로컬 GPU 작업은 API 비용에 들어가지 않습니다.

## 한계

- **사람 라벨이 없습니다.**
  - judge는 다른 계열의 두 번째 judge와의 일치도(quadratic kappa 0.71)로만 검증했습니다.
  - verifier는 SciFact와, agent 문장에 대한 verifier 간 일치도(NLI 대 LLM kappa 0.48)로만 검증했습니다.
  - 둘 다 사람과의 일치도를 대신할 수 없습니다.
- **실패 유형 분류는 LLM이 했습니다.**
- **연구 질문 48개**는 이 프로젝트용으로 직접 만든 것이며, 독립 평가자의 검토를 거치지 않았습니다.
- **verifier-on 조합의 citation precision/recall**은 답을 가지치기한 것과 같은 계열의 verifier로 쟀으므로 낙관적입니다.
- **108문항은 작은 표본입니다.** router의 신뢰구간은 같은 108문항을 다섯 번 나눈 데서 나온 것이지, 독립 표본이 아닙니다.
- **측정 환경**: 호스트 하나, 기계 하나에서 쟀습니다. agent grid의 지연은 캐시된 LLM 호출이 재사용되어 조합끼리 비교할 수 없고, 서빙 지연은 부하 테스트에서만 측정했습니다.
- **A/B는 LLM 사용자를 쓴 시뮬레이션입니다.** 질의별로 qrels와 70~76% 일치합니다.

## 재현

```
uv venv --python 3.11 .venv && uv pip install -e . torch sentence-transformers ... (docs/api.md 참고)
python scripts/download_data.py && python -m citeroute.data.prepare litsearch scidocs scifact arxiv
docker compose up -d vespa && (vespa/app 배포)            # vespa/app을 zip으로 묶어 :19071 prepareandactivate에 POST
for s in litsearch scidocs scifact arxiv; do python -m citeroute.search.embed $s; python -m citeroute.search.feed $s; done
bash scripts/tune_dev.sh && bash scripts/tune_dev2.sh && bash scripts/final_retrieval.sh
python scripts/es_bm25.py index && python scripts/es_bm25.py add-arxiv && python scripts/es_bm25.py eval --bench litsearch
python scripts/eval_verifier.py tune && python scripts/eval_verifier.py eval --llm gemini-2.5-flash-lite
python scripts/build_evalset.py && python scripts/run_agent.py --model claude-haiku-5-5 --method hybrid_linear --split all --judge --judge2
bash scripts/run_grid_all.sh && python scripts/analyze_grid.py && python scripts/run_router.py --bar 4
python scripts/escalation_router.py && python scripts/router_vs_hull.py && python scripts/router_auc.py
bash scripts/loadtest_all.sh && python scripts/loadtest_report.py
python scripts/interleave_ab.py --a hybrid_linear --b hybrid_rerank --queries litsearch_test --sources litsearch
bash scripts/serve.sh   # compose로 Vespa, Prometheus, Grafana를 띄우고 :8090에 API 실행
python scripts/make_tables.py && python scripts/cost_report.py --markdown
```

LLM 응답은 `cache/llm.sqlite`에 캐시됩니다(커밋하지 않음). 그래서 다시 돌리면 같은 호출은 비용 없이 재사용됩니다.
