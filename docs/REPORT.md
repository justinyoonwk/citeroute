# CiteRoute 프로젝트 보고서

이 문서는 CiteRoute 프로젝트의 전 과정을 한 곳에 정리한 문서입니다. 다루는 내용은 아키텍처, 데이터와 평가 설계, Phase별 구현, 모든 시행착오, 결과와 해석, 비용, 한계, 다음 할 일입니다.

다른 문서와의 관계:

- `README.md`는 결과 요약입니다.
- `IMPLEMENTATION.md`는 설계 결정과 실패의 기술적 배경입니다.
- `DECISIONS.md`는 결정을 한 줄씩 적은 목록입니다.
- `PLAN.md`는 구현 전에 세운 계획과 비용 추정입니다.

이 문서의 수치는 모두 `results/`에 있는 파일에서 가져왔습니다.

## 목차

1. [개요](#1-개요)
2. [전체 아키텍처](#2-전체-아키텍처)
3. [데이터와 평가 설계](#3-데이터와-평가-설계)
4. [Phase 0: 계획, API, 데이터 확인](#4-phase-0-계획-api-데이터-확인)
5. [Phase 1: Vespa hybrid 검색](#5-phase-1-vespa-hybrid-검색)
6. [Phase 2: Research agent와 LLM judge](#6-phase-2-research-agent와-llm-judge)
7. [Phase 3: Citation verifier](#7-phase-3-citation-verifier)
8. [Phase 4: 비용 기반 router](#8-phase-4-비용-기반-router)
9. [Phase 5: 서빙과 운영](#9-phase-5-서빙과-운영)
10. [Phase 6: MCP 서버](#10-phase-6-mcp-서버)
11. [시행착오 전체 목록](#11-시행착오-전체-목록)
12. [비용](#12-비용)
13. [한계](#13-한계)
14. [다음에 할 일](#14-다음에-할-일)
15. [파일 지도와 재현 방법](#15-파일-지도와-재현-방법)

---

## 1. 개요

### 목표

학술 논문 검색에서 검색 품질, 답변의 citation 신뢰성, 비용을 함께 **측정할 수 있는** 시스템을 만드는 것이 목표였습니다. 다루는 범위는 다음과 같습니다.

- 검색엔진(Vespa, Elasticsearch)을 쓴 검색/RAG 시스템
- eval set, LLM judge, A/B test 설계
- citation verification, router model
- 품질, 속도, 비용 사이의 균형

데모보다 측정, ablation, 실패 분석을 우선했습니다.

### 제약

- **하드웨어**: RTX 3090 24GB 한 장, RAM 32GB, Windows 10. Docker Desktop은 WSL2 위에서 동작합니다.
- **예산**: 유료 API 총 $30. Letsur gateway를 기본으로 쓰고, OpenRouter는 백업으로만 둡니다.
- **작업 방식**: Phase 0부터 6까지 단계별로 진행하고, 판단 근거는 DECISIONS.md에 남깁니다.
- **실험 원칙**:
  - 모든 수치는 스크립트로 재현할 수 있어야 합니다.
  - 실패도 지우지 않고 기록합니다.
  - test 데이터로 튜닝하지 않습니다.

### 한 줄 결과

| 질문 | 답 |
|---|---|
| 어떤 검색이 좋은가 | hybrid linear 결합 + cross-encoder rerank. 다만 SciDocs처럼 라벨이 인용 관계인 과제에서는 rerank가 손해였습니다 |
| 어떤 LLM이 좋은가 | claude-haiku-5-5가 judge 4.65, 통과율 99%, 질의당 $0.0009로, 17배 비싼 sonnet과 judge 점수가 같았습니다 |
| citation 검증은 효과가 있는가 | citation precision 0.73 → 0.87, recall 0.63 → 0.86. 대신 judge 점수는 조금 내려갑니다. 가장 큰 오류원은 verifier 자신이었습니다(오판 62%) |
| 질의별 router는 이득인가 | 아닙니다. 고정 config 두 개를 섞어 쓰는 것보다 낫지 않았습니다. 질문 텍스트로는 어떤 모델이 성공할지 예측할 수 없었습니다(AUC 0.42~0.63) |
| 서빙 병목은 어디인가 | 검색 엔진이 아니라 GPU 단계였습니다. 임베딩 때문에 hybrid는 약 40 QPS, cross-encoder 때문에 rerank는 약 9 QPS에서 막혔습니다 |
| 비용 | $30 중 $10.37. 그중 약 $1.8은 버그로 버려진 실행입니다 |

---

## 2. 전체 아키텍처

### 요청 흐름

```
                     ┌──────────────────────────────────────────────────────────────┐
  질문 ─────────────►│ Router                                                       │
                     │  입력: bge-small 질의 임베딩(PCA 16차원) + 수작업 feature 10개   │
                     │  config마다 logistic으로 P(통과) 예측                           │
                     │  P(통과) >= p* 인 config 중 가장 싼 것 선택                     │
                     └───────────────────────────┬──────────────────────────────────┘
                                                 │ config = 검색 × LLM × verifier
                                                 ▼
 ┌───────────────────────────┐  하위 질의   ┌───────────────────────────┐  초록 [1..10]  ┌────────────────────┐
 │ Research agent            │────────────►│ Vespa 8.788 (114만 문서)   │──────────────►│ 답변 LLM            │
 │ 1. 질의 분해 (1~3개)        │◄────────────│  bm25 (weakAnd)            │               │  Qwen2.5-7B (로컬)   │
 │ 2. 검색                    │    결과      │  dense (HNSW, bge-small)   │               │  claude-haiku-5-5   │
 │ 3. 충분성 확인 (최대 2라운드)│             │  hybrid linear / RRF       │               │  gemini-2.5-flash   │
 │ 4. 제목 기준 중복 제거       │             │  + bge-reranker-v2-m3 상위20│               │  claude-sonnet-5-5  │
 └───────────────────────────┘             └───────────────────────────┘               └─────────┬──────────┘
                                                                                                 │ [n] citation 답변
                                                                                                 ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │ Citation verifier (문장 × 인용 초록)                            │
                     │  1단계 NLI: DeBERTa-v3-large                                  │
                     │    p(entail) <= 0.02 → 근거 없음,  >= 0.99 → 근거 있음         │
                     │  2단계 LLM: 그 사이의 애매한 쌍만 (gemini-2.5-flash-lite)         │
                     │  loop: 근거 없는 문장 → 재검색 + 1회 수정 → 그래도 없으면 삭제    │
                     └───────────────────────────┬──────────────────────────────────┘
                                                 ▼
          FastAPI (/search, /answer) ── Prometheus ── Grafana (패널 10개)
                │                        └ 실패 요청 로그 (logs/failed_requests.jsonl)
                └── MCP 서버 (search_papers, verified_answer) ── Claude Code / Cursor
```

### 구성 요소와 실행 위치

| 구성 요소 | 기술 | 실행 위치 | 코드 |
|---|---|---|---|
| 검색 엔진 | Vespa 8.788.13, schema `paper` 1개 | Docker | `vespa/app/` |
| 비교용 검색 엔진 | Elasticsearch 8.15.3 | Docker | `scripts/es_bm25.py` |
| 임베딩, rerank | bge-small-en-v1.5, bge-reranker-v2-m3 | 호스트 Python (GPU) | `src/citeroute/search/` |
| 로컬 LLM | vLLM v0.10.1.1 + Qwen2.5-7B-Instruct-AWQ | Docker (GPU) | `docker-compose.yml` |
| API LLM | Letsur gateway (OpenAI Responses API 형식) | 외부 | `src/citeroute/llm.py` |
| agent | 질의 분해, 검색, 충분성 확인, 답변 | 호스트 | `src/citeroute/agent/` |
| verifier | NLI, LLM, cascade, ALCE 지표 | 호스트 (GPU) | `src/citeroute/verify/` |
| judge | gpt-5-mini, deepseek-v4.1-flash | 외부 | `src/citeroute/eval/judge.py` |
| router | config별 logistic, 배포용 클래스 | 호스트 | `src/citeroute/router/` |
| 서빙 | FastAPI + prometheus_client | 호스트 | `src/citeroute/serve/app.py` |
| 모니터링 | Prometheus 2.53, Grafana 11.1 | Docker | `monitoring/` |
| MCP | mcp 2.x MCPServer | 호스트 (stdio) | `src/citeroute/mcp/server.py` |

API를 compose가 아니라 호스트에서 돌리는 이유는 디스크입니다. CUDA와 torch가 든 이미지는 약 10GB가 필요한데, 작업 중 디스크 여유가 181MB까지 떨어진 적이 있었습니다(11장). `scripts/serve.sh` 한 번으로 compose 서비스와 API를 모두 띄웁니다.

### 단일 LLM client

모든 LLM 호출은 `src/citeroute/llm.py`의 `call()`을 거칩니다.

- **provider 라우팅**: Letsur(Responses API), 로컬 vLLM(`local/` 접두사), OpenRouter(`openrouter/` 접두사, 이번에는 쓰지 않음)로 나눕니다.
- **재시도**: 429, 5xx, timeout에는 지수 backoff로 재시도하고, 4xx는 바로 실패시킵니다.
- **incomplete 응답**: `status: incomplete`이면서 텍스트가 비어 있으면 토큰 예산을 2.5배로 늘려 한 번 재시도합니다(haiku 버그 이후 추가).
- **디스크 캐시**: `cache/llm.sqlite`, 입력 전체의 sha256을 키로 씁니다. 같은 실험을 다시 돌리면 비용이 들지 않습니다.
- **비용 기록**: 호출마다 `logs/cost.jsonl`에 모델, tag(phase), 토큰, 비용, 캐시 여부, 지연, GPU 초를 남깁니다.
- **예산 차단**: 누적 지출이 $27(예산의 90%)에 이르면 유료 호출이 `BudgetExceeded`를 냅니다.
- **비밀값 보호**: `.env`에서 읽고 어디에도 출력하지 않습니다. 저장소 전체 이력에서 토큰 문자열이 0건임을 확인했습니다.

---

## 3. 데이터와 평가 설계

### 데이터

| 데이터 | 출처 | 규모 | 용도 |
|---|---|---|---|
| arXiv cs.* | HF `librarian-bots/arxiv-metadata-snapshot` (Kaggle 덤프의 CC0 주간 미러, 2026-10-27) | 1,040,522편 | agent의 실제 검색 대상 |
| LitSearch | HF `princeton-nlp/LitSearch` | 질의 597개, 논문 64,183편 | 검색 벤치마크, agent 평가 질의 |
| SciDocs (BEIR) | HF `BeIR/scidocs` | 문서 25,657개, 질의 1,000개 | 검색 벤치마크 (test만) |
| SciFact (BEIR) | HF `BeIR/scifact` | 문서 5,183개, test 질의 300개 | 검색 벤치마크 |
| SciFact claims | allenai S3 release | train claim 919쌍, dev 340쌍 | verifier 평가 |
| ALCE | Gao et al. 2023 | 지표 정의만 | citation precision/recall |

네 corpus를 Vespa schema 하나에 `source` 필드로 구분해 넣었습니다(총 1,135,544 문서). 벤치마크 평가는 source 필터를 걸어 qrels를 그대로 쓰고, agent는 arxiv와 litsearch를 함께 검색합니다.

### 분할 (튜닝 전에 고정)

| 데이터 | dev (튜닝용) | test (보고용) |
|---|---|---|
| LitSearch | 179개 (query_set으로 층화한 30%) | 419개 |
| SciFact 검색 | BEIR train qrels에서 400개 | BEIR test 300개 |
| SciDocs | 없음 (튜닝에 쓰지 않음) | 1,000개 |
| SciFact claims | train으로 임계값 튜닝 | dev 340쌍으로 보고 (test 라벨은 비공개) |
| agent 평가셋 | 54개 | 54개 |

### agent 평가셋 (`config/evalset.jsonl`, 108문항)

- **LitSearch 질의 60개**: LitSearch dev에서 30개(agent dev로), LitSearch test에서 30개(agent test로) 뽑았습니다. 이렇게 하면 검색 튜닝에 쓴 질의가 agent test에 섞이지 않습니다. 품질 등급 2를 우선했고, query_set별로 7~8개씩 뽑았습니다.
- **연구 질문 48개**(`config/research_questions.csv`): lookup, comparison, recent, multi-hop 유형별 12개입니다. LoRA, ColBERT, HNSW, DPO 같은 주제로 직접 작성했습니다. 유형마다 dev와 test로 반씩 나눴습니다.

### 지표

| 영역 | 지표 |
|---|---|
| 검색 | nDCG@10 (bootstrap 95% CI), Recall@100, MRR@10, p50/p95 지연 |
| 답변 품질 | LLM judge가 relevance, groundedness, citation quality, completeness, overall을 1~5점으로 채점. 통과 = overall >= 4 |
| citation | ALCE 방식 citation recall/precision (함의 판정은 자체 verifier) |
| verifier | SciFact에서 supported 클래스의 precision, recall, F1 |
| router | held-out 통과율, 평균 품질, 질의당 비용(API + GPU 대리 비용) |
| 서빙 | 단계별 QPS, p50/p95/p99, 오류율, 단계별 시간 분해 |

### judge 설계

- **모델 선택**:
  - **주 judge**: gpt-5-mini(reasoning low). 생성 모델(Qwen, Claude, Gemini)과 다른 GPT 계열을 골라 self-preference 편향을 피했습니다.
  - **두 번째 judge**: deepseek-v4.1-flash. 네 번째 계열로, judge 간 일치도 측정에 씁니다.
- **입력**: judge는 질문, agent가 받은 초록 목록, 답변만 봅니다. 어떤 config가 만든 답인지는 모릅니다.
- **검증**: 사람 라벨 없이 judge 간 일치도(답변 216개)로 확인했습니다(6장, 13장).

---

## 4. Phase 0: 계획, API, 데이터 확인

### 한 일

1. Letsur API를 확인했습니다(`docs/api.md`).
   - 인증은 Bearer와 cf-aig 헤더 모두 동작했습니다.
   - `/v1/models`가 모델 145개를 반환했고, 그중 130개에 가격이 있었습니다.
   - 응답에 token usage가 포함됩니다.
2. 가격을 교차 확인했습니다. 두 곳에 모두 있는 모델 11개 표본에서 Letsur 가격이 OpenRouter 공시 가격과 같았습니다(deepseek만 약간 다름).
3. 모델 13개에 짧은 확인 요청을 보냈습니다. 지연과 reasoning 토큰 사용 여부, `temperature` 지원 여부 같은 특성을 기록했습니다.
4. 데이터셋 5종의 현재 위치, 라이선스, 크기를 직접 확인했습니다(`docs/data.md`).
5. GPU, 디스크, Docker를 점검했습니다. Docker 안에서 GPU가 보이는 것을 확인했고, 디스크 여유는 81GB였습니다.
6. `PLAN.md`를 작성했습니다(비용 추정표, 위험과 대응).

### 시행착오

- **Kaggle 인증 정보가 없었습니다.** arXiv 메타데이터를 Kaggle에서 받을 수 없어, 같은 덤프의 HF CC0 미러로 대체했습니다.
- **Windows 기본 인코딩(cp949) 때문에 OpenRouter 모델 목록 JSON을 읽지 못했습니다.** 이후 실행에는 모두 `PYTHONUTF8=1`을 붙였습니다.
- **`.gitignore`의 `data/` 패턴이 `src/citeroute/data/`까지 무시했습니다.** 루트 기준 `/data/`로 고쳤습니다. 첫 커밋에 로그와 egg-info가 들어간 것도 같은 커밋에서 정리했습니다.

---

## 5. Phase 1: Vespa hybrid 검색

### 설계

**schema** `paper`의 필드는 다음과 같습니다.

- 텍스트: title, abstract (BM25 활성화)
- 속성: id, source, year, categories
- 요약용: authors
- 벡터: embedding (`tensor<bfloat16>(x[384])`, HNSW, prenormalized-angular)

**rank profile**은 다섯 가지입니다.

| profile | 방식 |
|---|---|
| `bm25` | bm25(title) + bm25(abstract), weakAnd 검색 |
| `dense` | closeness(embedding), nearestNeighbor |
| `hybrid_linear` | (userQuery OR nearestNeighbor)로 후보를 모은 뒤, global-phase에서 `wl × normalize_linear(lex) + (1-wl) × normalize_linear(sem)` |
| `hybrid_rrf` | 같은 후보에 global-phase reciprocal rank fusion (k=60) |
| `hybrid_rerank` | hybrid_linear 상위 20개를 외부 cross-encoder로 다시 정렬 |

**임베딩과 feed**:

- 문서 임베딩은 GPU에서 Python으로 bge-small을 돌려 만듭니다. 길이순 정렬로 padding을 줄였고, arXiv 104만 편에 506초가 걸렸습니다.
- 벡터는 bfloat16 hex 문자열로 feed합니다. 문서당 1,536자로, JSON float의 약 3KB보다 작습니다. 컨테이너 안 `vespa-feed-client`로 104만 편을 565초에 넣었고 오류는 0건이었습니다.
- 질의 임베딩도 Python에서 합니다. 그래야 지연을 임베딩, Vespa, rerank 단계로 나눠 볼 수 있습니다.

### dev 튜닝

| 결정 | 근거 (dev nDCG@10) |
|---|---|
| hybrid linear wl = 0.3 | LitSearch와 SciFact 평균: 0.1 0.629, 0.2 0.6507, 0.3 0.6506, 0.5 0.6408, 0.7 0.609 |
| reranker = bge-reranker-v2-m3 | LitSearch dev: v2-m3 0.560, bge-reranker-base 0.513, ms-marco-MiniLM 0.487 |
| rerank 1차 검색 = hybrid_linear | 같은 v2-m3에서 linear를 1차로 쓰면 LitSearch 0.567, rrf를 1차로 쓰면 0.560 |
| rerank 상위 20개 | LitSearch: 20개 0.567, 50개 0.564, 100개 0.564. SciFact: 20개 0.773, 50개 0.759 |

### test 결과

| 방법 | LitSearch nDCG@10 | SciFact nDCG@10 | SciDocs nDCG@10 | LitSearch R@100 | p50 / p95 ms |
|---|---|---|---|---:|---|
| ES BM25 (같은 114만 문서) | 0.435 [0.394, 0.476] | 0.665 [0.622, 0.712] | 0.162 | 0.784 | 12.7 / 18.4 |
| Vespa BM25 | 0.407 [0.369, 0.447] | 0.644 [0.600, 0.691] | 0.159 | 0.644 | 19.4 / 33.9 |
| Vespa dense | 0.388 [0.348, 0.427] | 0.704 [0.659, 0.747] | 0.197 | 0.721 | 17.9 / 21.6 |
| Vespa hybrid RRF | 0.502 [0.461, 0.541] | 0.700 [0.657, 0.744] | 0.196 | 0.835 | 36.3 / 51.0 |
| Vespa hybrid linear | 0.510 [0.467, 0.551] | 0.727 [0.686, 0.767] | **0.205** | 0.836 | 36.6 / 49.8 |
| hybrid + rerank | **0.535** [0.494, 0.576] | **0.752** [0.712, 0.795] | 0.191 | 0.836 | 153.7 / 184.8 |

**외부 기준과의 대조**: BM25는 SciFact 0.665, SciDocs 0.162로 BEIR 논문 수치(0.665, 0.158)와 맞았습니다. dense(bge-small)의 SciFact 0.704도 MTEB 공개 수치(0.713)에 가깝습니다. 구현이 정상이라는 근거입니다.

### 해석

1. **hybrid linear 결합이 모든 벤치마크에서 단일 검색기를 이겼습니다.** RRF는 세 곳 모두 linear보다 낮았습니다. RRF는 순위만 쓰고 점수 차이를 버리는데, 이 데이터에서는 정규화한 점수 자체에 정보가 있었습니다.
2. **reranker는 워크로드에 따라 득실이 갈립니다.** 관련성 과제인 LitSearch와 SciFact에서는 +0.025였고, 인용 예측 과제인 SciDocs에서는 -0.014였습니다. 비용은 GPU에서 질의당 평균 94ms로, hybrid 지연의 약 4배입니다.
3. **Vespa BM25가 ES BM25보다 낮았습니다(예상하지 못한 부정적 결과).** dev ablation 결과는 다음과 같습니다.

   | 변형 | LitSearch dev R@100 | SciFact dev nDCG@10 |
   |---|---:|---:|
   | weakAnd (기본) | 0.654 | 0.665 |
   | exact OR | 0.707 | 0.627 |
   | weakAnd + stopword 제거 | 0.678 | 0.662 |
   | weakAnd {targetHits:1000} | 0.654 | 0.665 (효과 없음) |
   | ES english analyzer | 0.736 | 0.663 |

   - 긴 자연어 질의에서 weakAnd 가지치기가 깊은 recall을 잃었습니다. exact OR로 차이의 절반을 메울 수 있지만, SciFact에서는 손해였습니다.
   - 나머지 차이는 analyzer(stopword, Porter stemming)에서 옵니다.
   - test 수치를 이미 보고한 뒤라 설정은 바꾸지 않았습니다.
   - 같은 조건에서 연속으로 잰 BM25 지연도 ES가 빨랐습니다(p50 13~15ms 대 19.6ms). 다만 응답 크기가 다릅니다. Vespa는 제목을 포함한 요약을, ES는 id만 돌려줍니다.

### 시행착오

| 문제 | 증상 | 원인 | 해결 |
|---|---|---|---|
| localhost 지연 | Python에서 Vespa POST가 55ms (curl은 6ms) | Windows에서 Python `requests`로 `localhost`를 부르면 요청마다 약 45ms가 추가됨 | 모든 주소를 `127.0.0.1`로 바꿔 12ms. 이 수정이 없었다면 모든 지연 수치가 오염됐을 것 |
| 제어 문자 | SciDocs 문서 3개가 feed에서 HTTP 400 | Vespa string 필드가 제어 코드 포인트를 거부 | 전처리에서 제어 문자 제거 후 다시 feed |
| 연도 파싱 버그 | arXiv `versions` 열이 리스트가 아니라 문자열 | `versions[0]`이 "[" 문자 | 문자열 전체에서 첫 4자리 연도를 찾도록 수정(feed 전에 발견) |
| 질의 문법 | 첫 최종 실행이 SciDocs 질의 하나에서 중단 | `*`가 prefix 문법으로 해석됨. SciDocs 질의 251개에 `:`가 있어 field 문법으로 해석됨 | `clean_query()`로 `*`와 `:` 제거, 최종 평가 전체를 다시 실행. 중단된 로그는 보관 |
| smoke test 지연 | SciFact dev smoke 평가가 매우 느림 | 첫 rerank 호출 때 reranker 모델(1.1GB)을 그 자리에서 다운로드 | 모델을 미리 받는 스크립트 분리 |
| 다른 작업과의 경합 | 튜닝 중 측정한 지연이 들쭉날쭉 | 임베딩, feed와 GPU/CPU 경합 | dev 튜닝에서는 지연을 무시하고, 최종 지연은 유휴 상태에서 따로 측정 |
| 지연 측정 조건 차이 | ES는 9.5만 문서, Vespa는 114만 문서 | 조건이 다른 비교였음 | ES에도 arXiv 104만 편을 넣고 다시 측정(`es_bm25_fullcorpus`) |
| vLLM 이미지 pull 멈춤 | 28개 layer 중 27개에서 네트워크 0 | 연결 정지 | pull을 종료하고 다시 실행(완료된 layer 재사용) |

---

## 6. Phase 2: Research agent와 LLM judge

### agent 구현 (`src/citeroute/agent/agent.py`)

1. **decompose**: 질문을 키워드식 하위 질의 1~3개로 나눕니다(JSON 출력).
2. **search**: 하위 질의마다 상위 6개를 가져옵니다. 문서 id와 정규화한 제목으로 중복을 없앱니다.
3. **check**: 지금까지 찾은 논문 제목을 보고 부족하면 질의를 최대 2개 더 만듭니다(최대 2라운드).
4. **answer**: 하위 질의별 순위를 번갈아 섞어 초록 최대 10개를 고르고, 각 문장에 [n] citation을 단 답을 씁니다. 규칙은 다음과 같습니다.
   - 초록에 없는 내용은 쓰지 않습니다.
   - 근거가 없으면 없다고 말합니다.
   - 최대 8문장으로 씁니다.

각 호출의 모델, 토큰, 비용, 지연, GPU 초는 실행 결과에 기록됩니다.

### 결과 (hybrid linear 검색, 108문항)

| 생성 모델 | judge overall [95% CI] | 통과율 | groundedness | citation quality | completeness | LitSearch 정답 검색률 | 정답 인용률 | API $/질의 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| claude-haiku-5-5 | 4.65 [4.55, 4.74] | 0.99 | 4.88 | 3.74 | 4.57 | 0.48 | 0.45 | 0.00089 |
| Qwen2.5-7B (로컬) | 3.25 [3.03, 3.47] | 0.51 | 3.68 | 2.63 | 3.15 | 0.42 | 0.27 | 0 |

질문 유형별 judge overall:

| 모델 | lookup | comparison | recent | multihop |
|---|---:|---:|---:|---:|
| haiku | 4.71 | 4.42 | 4.67 | 4.50 |
| Qwen-7B | 3.15 | 4.00 | 3.92 | 2.42 |

**Qwen의 낮은 점수(2점 이하 30개)를 분석했습니다.** 24개가 lookup, 6개가 multihop이었고, 전형적인 실패는 세 가지였습니다.

- 초록에 답이 있는데도 "없다"고 결론 내림
- citation을 빠뜨림
- 관련 초록을 놓침

### judge 검증 (사람 라벨 없음)

두 번째 judge가 Phase 2 답변 216개를 모두 다시 채점했습니다.

| 항목 | Spearman | quadratic kappa | 통과 kappa | 완전 일치 |
|---|---:|---:|---:|---:|
| overall | 0.645 | 0.708 | 0.578 | 0.468 |
| groundedness | 0.637 | 0.708 | 0.614 | 0.551 |
| citation quality | 0.609 | 0.571 | 0.365 | 0.347 |
| completeness | 0.668 | 0.702 | 0.629 | 0.444 |
| relevance | 0.611 | 0.554 | 0.525 | 0.579 |

- 계열이 다른 두 judge가 overall에서 상당한 일치를 보였습니다(quadratic kappa 0.71).
- citation quality는 일치도가 가장 낮았습니다. judge 사이에서도 citation을 판단하는 기준이 흔들린다는 뜻이고, Phase 3에서 citation을 별도 지표로 잰 이유이기도 합니다.

### 시행착오

1. **답이 700토큰에서 잘렸습니다.** 첫 파일럿에서 haiku 답변이 출력 한도에 걸렸습니다. 한도를 1,200으로 올리고 "약 200단어" 지시를 추가했습니다. 충분성 확인의 JSON도 200토큰에서 잘려 400으로 올렸습니다.
2. **gemini-2.5-flash가 숨은 비용을 냈습니다.** 기본 thinking이 두 문장짜리 답에도 reasoning 토큰을 약 760개 써서 비용이 12배였습니다. `reasoning: minimal`로 바꿨습니다.
3. **두 번째 judge의 JSON이 잘렸습니다.** deepseek가 reasoning에 2,500토큰을 다 써서 108개 중 5개가 파싱에 실패했습니다. 6,000토큰으로 재시도하고, 잘린 JSON에서 점수를 정규식으로 복구하도록 했습니다.
4. **LitSearch 정답 매칭이 과소 집계됐습니다.**
   - 정답 검색률이 27.5%로 나와 조사해 보니, LitSearch 정답 논문의 arXiv 사본이 중복 제거에서 살아남아 id가 맞지 않았습니다.
   - 제목 매칭을 추가하자 47.5%가 됐습니다.
   - passage 출처를 세어 보면 arXiv가 472개, LitSearch가 120개였습니다.
5. **haiku의 숨은 adaptive thinking**(가장 큰 버그, 8장과 11장): Phase 2 haiku 결과도 이 영향을 받아 다시 돌렸습니다. judge 점수는 4.45에서 4.65로 올랐고, 비용은 $0.00108에서 $0.00089로 내렸습니다.

---

## 7. Phase 3: Citation verifier

### 구현 (`src/citeroute/verify/`)

- **NLIVerifier**: DeBERTa-v3-large (MNLI/FEVER/ANLI/LING/WANLI로 학습한 checkpoint)를 fp16 GPU로 씁니다. p(entail) 임계값으로 supported, partially, unsupported를 판정합니다.
- **LLMVerifier**: 초록과 문장을 주고 세 라벨 중 하나를 JSON으로 받습니다. "수치와 범위까지 맞아야 supported"라는 규칙을 둡니다.
- **CascadeVerifier**: NLI가 확신할 때(p <= 0.02 또는 >= 0.99)는 NLI만 쓰고, 그 사이만 LLM에 보냅니다.
- **CitationChecker**: 답변을 문장으로 나눈 뒤 (문장, 인용 초록) 쌍을 모아 한꺼번에 판정하고, ALCE의 citation recall과 precision을 계산합니다.
- **run_verified**: agent loop 안의 검증 단계입니다.
  1. 근거 없는 문장을 표시합니다.
  2. 그 문장을 질의로 재검색합니다.
  3. 새 초록을 더해 한 번 수정합니다.
  4. 다시 검증하고, 남은 근거 없는 문장은 지웁니다.

### SciFact 평가

임계값은 train claim 919쌍으로 정했습니다. NLI 임계값은 0.4였고(train F1 0.794), cascade 구간은 [0.02, 0.99]입니다. 이 구간 밖에서 NLI가 혼자 판정하는 비율은 69%, 그때의 정확도는 91%였습니다. 아래는 dev 340쌍에서 보고한 결과입니다.

| verifier | precision | recall | F1 | LLM 호출 | API $ |
|---|---:|---:|---:|---:|---:|
| NLI만 | 0.80 | 0.79 | 0.80 | 0 | 0 |
| flash-lite만 | 0.92 | 0.66 | 0.77 | 340 | 0.0204 |
| NLI → flash-lite | 0.90 | 0.71 | 0.79 | 111 (33%) | 0.0067 |
| Qwen-7B만 | 0.90 | 0.76 | 0.82 | 340 | 0 |
| **NLI → Qwen-7B** | **0.90** | **0.79** | **0.84** | 111 | 0 |

- cascade는 LLM 호출을 67% 줄이면서 LLM 수준의 precision을 유지했습니다.
- 로컬 Qwen이 flash-lite보다 나은 verifier였습니다(grid 이후 측정).

증거 유형별로 supported 예측 비율을 보면 다음과 같습니다.

| 증거 유형 | NLI | flash-lite | cascade | 바람직한 방향 |
|---|---:|---:|---:|---|
| SUPPORT | 0.79 | 0.66 | 0.71 | 높을수록 좋음 |
| CONTRADICT | 0.155 | 0.042 | 0.085 | 낮을수록 좋음 |
| 근거 없음 | 0.122 | 0.038 | 0.038 | 낮을수록 좋음 |

LLM은 보수적이고 NLI는 관대했습니다.

### agent loop 안에서의 효과 (108문항, 같은 질의를 off와 on으로 비교)

| 검색 / LLM | judge off → on (p) | citation precision | citation recall | 문장 수 | 추가 API $/질의 |
|---|---|---|---|---|---:|
| bm25 / haiku | 4.62 → 4.44 (0.048) | 0.69 → 0.89 | 0.60 → 0.86 | 6.1 → 4.8 | 0.0011 |
| hybrid / haiku | 4.65 → 4.53 (0.13) | 0.73 → 0.87 | 0.63 → 0.86 | 6.2 → 5.1 | 0.0011 |
| rerank / haiku | 4.62 → 4.44 (0.053) | 0.71 → 0.86 | 0.62 → 0.85 | 6.1 → 4.9 | 0.0011 |
| bm25 / flash | 4.40 → 4.27 (0.12) | 0.83 → 0.88 | 0.80 → 0.92 | 6.3 → 5.9 | 0.0015 |
| hybrid / flash | 4.51 → 4.34 (0.050) | 0.78 → 0.88 | 0.78 → 0.93 | 6.4 → 5.6 | 0.0016 |
| rerank / flash | 4.50 → 4.50 (1.0) | 0.83 → 0.89 | 0.83 → 0.94 | 6.3 → 6.0 | 0.0014 |
| bm25 / 로컬 | 3.28 → 3.30 (0.88) | 0.68 → 0.80 | 0.55 → 0.87 | 5.2 → 2.9 | 0.0004 |
| hybrid / 로컬 | 3.25 → 3.32 (0.51) | 0.69 → 0.79 | 0.57 → 0.87 | 5.0 → 3.2 | 0.0005 |
| rerank / 로컬 | 3.15 → 3.24 (0.43) | 0.62 → 0.84 | 0.49 → 0.87 | 5.4 → 3.4 | 0.0003 |
| rerank / sonnet | 4.62 → 4.55 (0.27) | 0.82 → 0.96 | 0.66 → 0.92 | 9.4 → 7.2 | 0.0151 |

- **10개 조합 모두에서 citation precision과 recall이 유의하게 올랐습니다**(모두 p < 0.01).
- **judge 점수는 대부분 조금 내려갔습니다.** 문장이 지워지면서 completeness가 0.2~0.5 떨어졌기 때문입니다.
- **로컬 모델은 judge 점수가 오히려 약간 올랐습니다.** 원래 근거 없는 문장이 많아서, 지우는 것이 득이 됐습니다.
- **주의할 점**: 가지치기와 측정에 같은 계열의 verifier를 쓰므로, citation 개선 폭은 낙관적입니다.

### 전략 비교 (hybrid / haiku)

| 전략 | judge | completeness | citation precision | citation recall | 문장 수 | API $/질의 |
|---|---:|---:|---:|---:|---:|---:|
| off | 4.65 | 4.57 | 0.73 | 0.63 | 6.2 | 0.00089 |
| 삭제만 | 4.50 | 4.17 | 0.89 | 0.84 | 4.7 | 0.00113 |
| 재검색과 수정 후 삭제 | 4.53 | 4.23 | 0.87 | 0.86 | 5.1 | 0.00202 |

재검색과 수정은 비용이 거의 2배인데 개선은 미미했습니다. 다시 한다면 삭제만 하는 방식을 기본으로 하겠습니다.

### 실패 유형 분석

loop 전에 걸러진 문장 160개(hybrid/haiku, hybrid/로컬, hybrid/flash, rerank/sonnet)를 gpt-5-mini로 분류했습니다. 사람이 확인하지 않은 LLM 분류입니다.

| 유형 | 개수 | 비율 |
|---|---:|---:|
| verifier 오판 (실제로는 뒷받침됨) | 99 | 62% |
| 어떤 초록에도 근거 없음 | 26 | 16% |
| 엉뚱한 문서 인용 | 16 | 10% |
| 과잉 일반화 | 14 | 9% |
| 기타 | 4 | 2.5% |
| 수치 왜곡 | 1 | 0.6% |

**가장 큰 오류원은 생성 모델이 아니라 verifier였습니다.** 오판 사례는 두 가지 패턴이 대부분이었습니다.

1. **초록들 자체에 대한 메타 문장**: 예를 들어 "어느 초록도 연속 프롬프트와 이산 프롬프트를 직접 비교하지 않는다". 초록 하나와 대조해서는 이런 문장을 검증할 수 없습니다.
2. **여러 인용을 합쳐야 성립하는 문장**: 예를 들어 "T5-XXL에서 2~3배 [3], Chinchilla에서 2~2.5배 [4]". 초록을 하나씩 보면 둘 다 일부만 뒷받침하고, 512토큰 concat 근사는 조합을 잘라 버립니다.

config별로 보면 로컬 Qwen은 진짜 오류가 21건, verifier 오판이 11건으로 실제 생성 오류가 많았습니다. sonnet은 진짜 오류 14건, 오판 42건이었습니다. **강한 모델일수록 걸러진 문장 중 오판의 비중이 큽니다.**

이 문제는 MCP 데모에서도 그대로 나타났습니다. 최신 동향 질문 하나에 "검증할 수 있는 문장이 없다"는 답이 나왔습니다(`results/mcp_demo.txt`).

### verifier 간 일치도 (agent 문장 80쌍, 사람 라벨 없음)

| 비교 | 3클래스 kappa | supported 여부 일치율 |
|---|---:|---:|
| NLI 대 LLM | 0.48 | 0.79 |
| NLI 대 cascade | 0.68 | 0.88 |
| LLM 대 cascade | 0.79 | 0.91 |

### 시행착오

- **CPU에서 NLI를 돌리려다 막혔습니다.**
  - grid 실행 중에 GPU를 피하려고 시도했는데, `CUDA_VISIBLE_DEVICES=""`가 Windows에서 무시됐습니다(빈 환경 변수가 삭제됨).
  - `-1`로 바꾸자 이번에는 segfault가 났습니다.
  - 결국 grid가 끝난 뒤 GPU에서 실행했습니다.
- **GPU 메모리가 남아 있는데 CUDA OOM이 났습니다.** grid와 동시에 NLI 프로세스를 띄우자 "16GB free"인데도 실패했습니다. WDDM에서 GPU 할당이 시스템 commit 메모리를 쓰기 때문입니다. 이후 GPU 프로세스는 한 번에 하나만 돌렸습니다.
- **argparse 버그**: 선택적 위치 인자 뒤에 nargs="*" 인자를 두자 파일 목록이 인식되지 않았습니다. 하위 명령을 직접 분기하도록 고쳤습니다.
- **cascade 비용이 0으로 기록됐습니다.** 캐시 적중이 비용을 가렸기 때문입니다. 토큰 수와 가격으로 항상 다시 계산하는 `cost_est` 필드를 추가했습니다.

---

## 8. Phase 4: 비용 기반 router

### grid

- **구성**: 20개 조합 × 108문항 = 답변 2,160개. 모든 답변을 gpt-5-mini가 채점하고 citation checker로 검사했습니다.
  - {bm25, hybrid, rerank} × {로컬 Qwen, haiku, flash} × verifier {off, on} = 18개
  - sonnet + rerank의 off와 on = 2개 (상위 등급)
- **verifier-on 조합**은 같은 (검색, LLM)의 off 결과를 첫 초안으로 재사용하고 그 뒤에 loop를 돌립니다. 그래서 on의 비용은 초안 비용과 loop 비용의 합입니다.
- **비용 산정**:
  - API 비용은 기록된 토큰 수에 공시 가격을 곱해 계산합니다. 캐시 적중과 무관하게 같은 값이 나옵니다.
  - GPU 대리 비용은 다음 시간의 합에 $0.30/h(RTX 3090 대여가 기준)를 곱한 값입니다.
    - 로컬 LLM 시간: 호출마다 "지연 ÷ 동시에 처리 중인 로컬 요청 수 평균"
    - 검색당 임베딩 10ms와 rerank 94ms(유휴 GPU에서 측정)
    - verifier 호출당 NLI 17.2ms

### 조합별 결과 (일부, 전체는 `results/tables/grid.md`)

| 조합 | judge | 통과율 | citation P | citation R | API $/질의 | 총 $/질의 |
|---|---:|---:|---:|---:|---:|---:|
| hybrid / 로컬 / off | 3.25 | 0.51 | 0.69 | 0.57 | 0 | 0.00015 |
| hybrid / haiku / off | 4.65 | 0.99 | 0.73 | 0.63 | 0.00089 | 0.00089 |
| rerank / flash / off | 4.50 | 0.91 | 0.83 | 0.83 | 0.00192 | 0.00196 |
| hybrid / haiku / on | 4.53 | 0.94 | 0.87 | 0.86 | 0.00202 | 0.00205 |
| rerank / sonnet / off | 4.62 | 0.93 | 0.82 | 0.66 | 0.01525 | 0.01528 |
| rerank / sonnet / on | 4.55 | 0.93 | 0.96 | 0.92 | 0.03037 | 0.03045 |

관찰:

- haiku가 가성비 면에서 압도적입니다. sonnet은 비용이 17배인데 judge 점수가 오르지 않았습니다.
- flash는 citation 지표가 haiku보다 좋지만 judge 점수는 낮습니다.
- **judge는 citation precision을 거의 반영하지 않았습니다.** haiku-off는 judge 점수가 가장 높고 citation precision은 가장 낮습니다.

### router

- **모델**:
  - 입력: 질의의 bge-small 임베딩을 PCA로 16차원에 줄인 것과 수작업 feature 10개(길이, 대문자 비율, 비교, 최신, multi-hop, 문헌 탐색 키워드 등)
  - config마다 logistic(C=0.5)으로 P(통과)를 예측합니다.
- **선택 규칙**: P(통과)가 p\* 이상인 config 중 학습 데이터 평균 비용이 가장 낮은 것을 고르고, 해당하는 config가 없으면 P(통과)가 가장 높은 것을 고릅니다. p\*를 바꿔 가며 곡선을 그립니다.
- **분할**: 5개를 썼습니다. 고정 dev→test 분할 1개와, 유형별로 층화한 50:50 무작위 분할 4개입니다. 하이퍼파라미터는 미리 고정했고 test로 튜닝하지 않았습니다.
- **통과 기준**: 세 가지를 썼습니다. judge >= 4, judge = 5, judge >= 4이면서 citation precision >= 0.8.
- **기준선**:
  - 항상 가장 싼 config, 항상 judge 최고 config, 항상 통과율 최고 config, 항상 가장 비싼 config
  - 무작위, 키워드 규칙, oracle
  - **고정 config 조합 상한**: 아무 두 고정 config를 무작위로 섞었을 때의 최선값으로, 사후에 고른 엄격한 기준선입니다.

![router](../results/figures/router_pareto_bar4.png)

| 통과 기준 | 동작점 | router 통과율 | 비용 $/질의 | 같은 비용의 조합 상한 | oracle |
|---|---|---:|---:|---:|---|
| judge >= 4 | p\*=0.7 | 0.678 | 0.00050 | 0.735 | |
| judge >= 4 | p\*=0.9 | 0.900 | 0.00076 | 0.908 | $0.00027에서 1.000 |
| judge >= 4 | p\*=0.99 | 0.996 | 0.00090 | 0.991 | |
| judge = 5 | p\*=0.5 | 0.622 | 0.00088 | 0.658 | $0.00058에서 0.993 |
| judge = 5 | p\*=0.95 | 0.685 | 0.00508 | 0.688 | |
| 신뢰 기준 | p\*=0.8 | 0.659 | 0.00224 | 0.778 | |
| 신뢰 기준 | p\*=0.99 | 0.759 | 0.01288 | 0.810 | $0.00047에서 1.000 |

### 해석

1. **천장 효과가 있었습니다.** judge >= 4 기준에서 haiku가 99% 통과하므로, "항상 최고 config"를 이기는 것은 의미가 없습니다. 그래서 고정 config 조합 상한과 비교했습니다.
2. **router는 조합 상한을 넘지 못했습니다.** 통과율이 높은 구간에서는 ±0.03 이내로 비슷했고, 비용이 낮은 구간에서는 조합보다 낮았습니다.
3. **원인은 질문 텍스트에 신호가 없다는 것입니다.** 질의 feature로 config별 통과 여부를 예측한 held-out AUC는 0.42~0.63이었습니다(`results/router/pass_predictability.json`). 예를 들어 hybrid/로컬/off는 0.59, bm25/로컬/off는 0.48입니다.
4. **여지는 큽니다.** oracle은 haiku 비용의 31%로 100% 통과합니다. 로컬 모델은 질문 절반을 통과시킬 수 있는데, 문제는 그 절반을 질문만 보고 알아낼 수 없다는 것입니다.
5. **escalation 라우팅**을 로그로 오프라인 시뮬레이션했습니다. 로컬 초안을 만들고, verifier가 잰 citation recall이 τ 미만이면 haiku로 넘기는 방식입니다.
   - 신호는 질의 feature보다 나았습니다(AUC 0.69).
   - 하지만 검증 비용이 약 $0.0003이라, 초안 비용과 합치면 haiku를 바로 부르는 것보다 비쌌습니다. 예를 들어 τ=0.8에서 통과율 0.93, $0.00117이었고, 항상 haiku는 0.99, $0.00089입니다.
6. **실패 유형**: p\*=0.8에서 router가 틀린 질의를 유형별 빈도로 정규화하면 comparison 37%, multihop 27%, lookup 18%, recent 17%입니다. 복합 질문에서 더 많이 틀렸습니다.
7. **제품 관점의 결론**:
   - 현재 가격에서는 저가 API 모델과 hybrid 검색이 기본값입니다.
   - 추가 비용은 verifier 단계에 쓰고, 그 가치는 judge 점수가 아니라 citation 지표로 판단합니다.
   - 라우팅은 강한 모델이 훨씬 비싸면서 측정상 확실히 좋을 때만 의미가 있습니다.

### 시행착오 (이 프로젝트에서 가장 많은 문제가 몰린 단계)

1. **첫 grid가 너무 느렸습니다.** worker 6개, 동시성 8로 돌리니 질의당 순차 API 호출이 약 8개라 (검색, LLM) 쌍 하나에 약 17분이 걸렸습니다. worker 12개, 동시성 16으로 다시 시작했고, 캐시 덕분에 끝난 호출은 재사용됐습니다.
2. **Windows commit 한도에 걸렸습니다.** rerank 단계에서 cross-encoder를 올리다 `os error 1455`(페이징 파일이 너무 작음)로 실패했습니다. ES를 멈추고 다시 돌렸습니다.
3. **KeyError 하나에 프로세스 전체가 죽었습니다.** 빈 답변에서 `run_verified`가 `after` 키 없이 반환해 grid 전체가 중단됐습니다. 빈 답을 처리하도록 고치고, 질의 단위로 예외를 격리했습니다.
4. **숨은 adaptive thinking**(가장 비싼 버그):
   - **증상**: verifier-on haiku의 judge 점수가 4.41에서 3.68로 떨어졌고, 108개 중 20개가 빈 답이었습니다. 가지치기 후 recall은 1에 가까워야 하는데 0.71에 그쳤습니다.
   - **추적**:
     1. 사례 ls0079를 단계별로 재현하니 revise 호출이 빈 문자열을 반환했습니다.
     2. 원본 응답은 `status: incomplete`, `max_output_tokens`, 1,200토큰이었고, reasoning 항목 뒤의 메시지가 비어 있었습니다.
     3. usage에는 reasoning_tokens가 0으로 나왔습니다.
     4. 같은 프롬프트를 비교하니 기본 설정은 1,215토큰에 154단어, minimal은 291토큰에 124단어였습니다.
   - **영향 범위**: 첫 답변 단계에서도 108개 중 15~16개가 같은 이유로 잘렸습니다. sonnet도 같은 계열이라 다시 돌렸습니다.
   - **수정**:
     1. Claude 모델을 모두 `reasoning: minimal`로 돌립니다.
     2. client가 incomplete 빈 응답을 재시도합니다.
     3. verifier loop가 빈 답을 반환하지 않습니다(수정본이 비면 초안을 가지치기하고, 검증할 문장이 없으면 그렇다고 답함).
   - **비용**: 약 $1.8이 버려졌습니다. 이전 결과는 `runs/archive_v1_adaptive_thinking/`에 보관했습니다.
   - **교훈**: 출력 토큰 수와 눈에 보이는 텍스트 양이 맞지 않으면 그것 자체가 신호입니다.
5. **디스크가 거의 다 찼습니다(두 번).**
   - **원인**: vLLM v0.10.1.1 이미지가 압축 해제 후 31GB였습니다. 게다가 vLLM이 GPU를 잡는 동안 WSL2 VM(vmmem)이 commit 메모리를 29.9GB 점유해 pagefile이 26.8GB에서 31.8GB로 커졌습니다.
   - **경과**: 디스크 여유가 181MB까지 떨어졌습니다. 이후 grid 순서를 바꿔 vLLM을 끈 채 API 모델을 먼저 돌렸지만, 로컬 단계에서 다시 1.1GB까지 떨어졌습니다.
   - **조치**: 재생성할 수 있는 프로젝트 파일만 지웠습니다.
     - arXiv 원본 parquet 2.7GB
     - LitSearch corpus parquet
     - 쓰지 않는 모델 3개
     - arXiv 임베딩 800MB
     - 처리된 arXiv jsonl 1.5GB

     사용자의 기존 파일과 캐시는 건드리지 않았습니다. vLLM을 멈추자 디스크 15GB가 바로 돌아왔습니다.
6. **지연 수치가 무의미했습니다.** 같은 질문의 decompose 호출은 config가 달라도 캐시를 공유해, grid의 지연을 조합끼리 비교할 수 없었습니다. 서빙 지연은 Phase 5 부하 테스트로만 보고합니다.
7. **GPU 시간이 부풀려졌습니다.** 처음에는 실측한 검색 시간을 썼는데, 다른 프로세스와의 경합 때문에 실제보다 컸습니다(hybrid 질의당 1.5초 등). 유휴 GPU에서 잰 단계별 단가(임베딩 10ms, rerank 94ms)에 검색 횟수를 곱하는 방식으로 바꿨습니다.
8. **피클한 router를 API가 불러오지 못했습니다.** 배포용 router 클래스가 스크립트의 `__main__`에 정의돼 있었기 때문입니다. 클래스를 `src/citeroute/router/router.py`로 옮기고 다시 피클했습니다.
9. **plot의 무작위 혼합 선이 틀렸습니다.** 로그 축 위에 직선으로 그렸는데, 비용에 대해 선형인 혼합은 로그 축에서는 곡선이어야 합니다. 50개 점으로 다시 그렸습니다. 이 과정에서 router가 혼합보다 낫지 않다는 사실도 드러났습니다.

---

## 9. Phase 5: 서빙과 운영

### FastAPI (`src/citeroute/serve/app.py`)

- `GET /search`: LLM 없이 검색만 합니다. 부하 테스트 대상입니다.
- `POST /answer`: agent를 실행합니다. `config`를 주지 않으면 router가 고릅니다.
- `GET /metrics`: Prometheus 지표를 내보냅니다.
  - 요청 수, 엔드포인트별·방법별 지연 히스토그램, 단계별(임베딩, Vespa, rerank) 지연
  - 단계·모델별 API 비용, 토큰, verifier 판정 분포, 사용된 config
- 실패한 요청은 payload와 trace를 포함해 `logs/failed_requests.jsonl`에 남깁니다.

### 부하 테스트

**엔진 수준**(vespa-fbench, 컨테이너 안, arXiv 104만 문서 대상 BM25, 상위 10개, closed loop, 단계당 30초):

| 클라이언트 | QPS | p50 ms | p95 ms | p99 ms | 실패 |
|---:|---:|---:|---:|---:|---:|
| 1 | 27.9 | 33.5 | 61.2 | 78.8 | 0 |
| 4 | 108.8 | 34.0 | 64.9 | 86.6 | 0 |
| 16 | 284.7 | 51.8 | 99.2 | 130.9 | 0 |
| 32 | 291.4 | 100.4 | 199.9 | 259.3 | 0 |
| 64 | 268.2 | 217.9 | 428.2 | 521.0 | 0 |

**API 수준**(FastAPI /search, uvicorn worker 1개, open-loop, 단계당 30초):

| 방법 | 목표 QPS | 달성 QPS | p50 | p99 | 임베딩 ms | Vespa ms | rerank ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 40 | 40.0 | 37.7 | 86.6 | 0 | 38.3 | 0 |
| bm25 | 160 | 159.6 | 49.5 | 112.9 | 0 | 47.9 | 0 |
| hybrid | 40 | 40.0 | 63.9 | 120.5 | 15.3 | 48.4 | 0 |
| hybrid | 80 | 73.0 | 1427.9 | 2887.9 | 451.1 | 54.2 | 0 |
| rerank | 8 | 8.0 | 247.0 | 407.7 | 68.1 | 49.3 | 131.0 |
| rerank | 12 | 9.3 | 4842.1 | 8892.0 | 1637.2 | 51.7 | 1727.6 |

**병목 분해**:

- **bm25**: 160 QPS까지 포화하지 않았습니다. 엔진 한계는 약 290 QPS입니다.
- **hybrid**: 80 QPS에서 Vespa 시간은 거의 그대로(48ms → 54ms)인데 임베딩이 15ms에서 451ms로 늘었습니다. Python worker 하나 안의 GPU 락 뒤에서 질의 임베딩이 줄을 서기 때문입니다.
- **rerank**: cross-encoder가 처리량을 약 9 QPS로 묶습니다. 같은 락을 공유하므로 임베딩 시간도 함께 늘었습니다.
- **open-loop가 중요한 이유**: closed-loop 클라이언트였다면 이 큐잉이 처리량 감소로만 보이고 지연으로는 드러나지 않았을 것입니다.
- **개선 방향**: 요청 사이에서 임베딩과 rerank를 묶어 처리하고(micro-batching), worker를 늘립니다. 검색 엔진은 한계가 아닙니다.

### 증분 색인 (`scripts/incremental_index.py`)

1. arXiv API로 최신 cs.* 논문을 가져옵니다(요청 간격 3초, 일반 User-Agent).
2. 상태 파일에 적힌 마지막 게재 시각 이후의 논문만 고르고, Vespa에 이미 있는 것은 제외합니다.
3. bge-small로 임베딩한 뒤 `/document/v1`로 PUT합니다. 재색인이나 재배포는 필요 없습니다.
4. PUT 직후부터 검색 API에서 보일 때까지의 시간을 잽니다.

결과는 다음과 같습니다.

- 첫 실행에서 2026-11-25까지 게재된 200편을 추가했습니다(가져오기 8.0초, 임베딩 0.3초, feed 3.7초). 검색 가능해지기까지 p50 11.6ms, 최대 58.6ms였습니다.
- 두 번째 실행에서는 새 논문이 0편이라 상태 파일이 동작함을 확인했습니다.
- 추가한 논문("MidasTUI")이 검색 API에서 1위로 나왔습니다.
- 총 문서 수는 1,135,544에서 1,135,744로 늘었습니다.
- 주기 실행을 전제로 만들었고, 스케줄러 등록은 하지 않았습니다.

### 모니터링

- **Prometheus**가 API(`host.docker.internal:8090`)와 Vespa(`:19092/prometheus/v1/values`)를 5초마다 수집합니다.
- **Grafana**는 데이터소스와 대시보드(패널 10개)를 provisioning으로 자동 등록합니다.
  - 패널: 요청률, 오류율, 검색 지연 p50/p95/p99, 단계별 p95, 단계·모델별 API 비용, verifier 판정 분포, 사용된 config, answer 지연, Vespa 질의 지연, Vespa 문서 수
- **데모 트래픽**(`scripts/monitoring_demo.py`): 검색 300건, answer 6건, 잘못된 요청 3건을 보냈습니다. 이후 Prometheus 질의 결과를 `results/monitoring/snapshot.json`에 저장했습니다.
  - 확인된 값: 방법별 지연(rerank p50 336ms, bm25 36ms), 모델별 비용, verifier 판정(supported 9, uncited 3, partially 1, unsupported 1), Vespa 문서 수 1,135,544
- **발견한 문제**: 잘못된 `method`를 보내면 4xx가 아니라 HTTP 500이 나옵니다. 실패 로그에는 남지만, 원래는 입력 검증 오류로 처리해야 합니다.
- **주의**: 데모 answer는 평가셋 질문이라 캐시를 탔습니다. 그래서 answer 지연은 의미가 없습니다.

### offline A/B (team-draft interleaving)

- **방법**:
  - 두 ranking의 결과를 team-draft 방식으로 섞어 10개를 보여줍니다. 매 라운드마다 동전을 던져 어느 쪽이 먼저 고를지 정합니다.
  - gemini-2.5-flash-lite가 사용자를 대신해 열어볼 결과를 고릅니다.
  - 클릭이 더 많은 쪽이 그 질의에서 이깁니다.
- **성격**: 시뮬레이션이며, 실제 사용자 데이터가 아닙니다.

| 비교 | 질의 | A 승 : B 승 : 무승부 | sign test p | qrels nDCG 방향과의 일치 |
|---|---|---|---:|---:|
| hybrid 대 rerank | LitSearch test 419 | 106 : 184 : 129 | 5e-6 | 70% (100개 질의) |
| bm25 대 hybrid | LitSearch test 419 | 76 : 219 : 124 | 3e-17 | 76% (118개 질의) |
| hybrid 대 rerank | agent 평가 질문 108 (arXiv) | 37 : 35 : 36 | 0.91 | qrels 없음 |

- LitSearch에서는 승자가 offline nDCG와 같았습니다(0.535 > 0.510, 0.510 > 0.407).
- arXiv 대상 agent 질문에서는 n=108로 reranker 효과가 드러나지 않았습니다.
- **위치 편향**: 시뮬레이션 사용자의 클릭률이 1위 0.64에서 9위 0.23으로 떨어졌습니다. 실제 사용자와 비슷한 위치 편향이 있다는 뜻이고, team-draft의 무작위화가 이 편향을 상쇄합니다.
- 비용은 세 번 실행에 $0.09였습니다.

### 시행착오

- **fbench 파싱이 실패했습니다.** percentile 줄의 공백 개수가 달라 정규식이 맞지 않았습니다. 정규식을 고쳤습니다.
- **API의 기본 router가 로컬 모델을 골랐는데 vLLM이 꺼져 있었습니다.** 데모 질문은 캐시 덕분에 응답했습니다. 실제 운영이라면 실패해 실패 로그에 남았을 것입니다.

---

## 10. Phase 6: MCP 서버

- **구현**: `src/citeroute/mcp/server.py`
  - `search_papers(query, k, method, year_min)`: arXiv 104만 편을 검색합니다.
  - `verified_answer(question, config)`: citation을 검증한 답과 참고문헌, verifier 결과, 비용을 돌려줍니다.
- **설계**: 서버는 FastAPI를 부르는 얇은 HTTP 클라이언트입니다. 그래서 Claude Code나 Cursor도 다른 클라이언트와 똑같은 router, verifier, 지표를 거칩니다.
- **테스트**: `scripts/test_mcp.py`가 공식 MCP 클라이언트로 서버를 stdio 하위 프로세스로 띄웁니다. 도구 목록을 확인하고 두 도구를 호출합니다.
  - `search_papers`: 2024년 이후 citation 검증 논문 5편을 찾았습니다(VeriCite, CiteCheck 등).
  - `verified_answer` (LoRA 질문): citation 4개가 달린 답을 냈고, verifier citation recall과 precision은 0.80이었습니다(`results/mcp_demo_lora.txt`).
  - `verified_answer` (최신 동향 질문): "검증할 수 있는 문장이 없다"는 답이 나왔습니다(`results/mcp_demo.txt`). 7장의 verifier 오판 문제가 그대로 드러난 사례입니다.
- **등록 방법**: `claude mcp add citeroute -- <repo>/.venv/Scripts/python -m citeroute.mcp.server`
- **시행착오**: mcp 2.x에서 `FastMCP`가 `MCPServer`로 이름이 바뀌어 첫 import가 실패했습니다.

---

## 11. 시행착오 전체 목록

시간 순서입니다. "영향"은 수치나 비용에 미친 영향입니다.

| # | 단계 | 문제 | 원인 | 해결 | 영향 |
|---:|---|---|---|---|---|
| 1 | P0 | Kaggle에서 arXiv를 받을 수 없음 | 인증 정보 없음 | HF CC0 미러 사용 | 없음 |
| 2 | P0 | `.gitignore`가 소스 디렉터리를 무시 | `data/` 패턴 | `/data/`로 루트 고정 | 없음 |
| 3 | P0 | JSON 읽기 실패 | Windows cp949 | `PYTHONUTF8=1` | 없음 |
| 4 | P1 | arXiv 연도가 틀리게 파싱됨 | `versions`가 문자열 | 정규식으로 수정 | feed 전에 발견 |
| 5 | P1 | feed 400 오류 3건 | 제어 문자 | 전처리에서 제거 | 없음 |
| 6 | P1 | 모든 POST에 45ms 추가 | Windows의 `localhost` 처리 | `127.0.0.1` | 수정 전 지연 수치 폐기 |
| 7 | P1 | vLLM pull 멈춤 | 연결 정지 | 다시 pull | 약 20분 지연 |
| 8 | P1 | 최종 평가 중단, 질의 251개 오해석 | Vespa 질의 문법(`*`, `:`) | `clean_query()`, 전체 재실행 | 수치 재측정 |
| 9 | P1 | Vespa BM25 < ES BM25 | weakAnd 가지치기, analyzer | ablation으로 원인 규명, 설정 유지 | 발견 사항으로 보고 |
| 10 | P1 | ES와의 지연 비교 조건 불일치 | ES 9.5만 문서 대 Vespa 114만 문서 | ES에도 arXiv 추가 후 재측정 | 공정 비교 |
| 11 | P2 | 답 잘림 | 토큰 한도 700 | 1,200으로 | 없음 |
| 12 | P2 | flash 비용 12배 | 기본 thinking 약 760토큰 | `reasoning: minimal` | 없음 |
| 13 | P2 | 두 번째 judge 실패 5건 | reasoning이 2,500토큰 소진 | 6,000토큰으로 재시도, 잘린 JSON 복구 | 없음 |
| 14 | P2 | 정답 검색률 과소 집계(27.5%) | arXiv 사본이 중복 제거에서 남음 | 제목 매칭 추가(47.5%) | 지표 수정 |
| 15 | P3 | NLI 별도 프로세스 OOM | WDDM의 commit 메모리 | GPU 프로세스 하나씩 실행 | 작업 순서 조정 |
| 16 | P3 | CPU 경로 실패 | 빈 환경 변수 무시, segfault | grid 뒤 GPU에서 실행 | 없음 |
| 17 | P3 | 비용이 0으로 기록됨 | 캐시 적중 | 토큰 기반 `cost_est` | 지표 수정 |
| 18 | P4 | grid가 너무 느림 | 동시성 부족 | worker 12, 동시성 16 | 재시작 |
| 19 | P4 | reranker 로드 실패 | pagefile 부족 | ES 중지 | 재실행 |
| 20 | P4 | grid 크래시 | 빈 답에서 KeyError | 수정, 질의 단위 격리 | 재시작 |
| 21 | P4 | **verifier-on 답의 20%가 빈 답** | **haiku의 숨은 adaptive thinking** | minimal, incomplete 재시도, fallback | **약 $1.8 손실, 전체 재실행** |
| 22 | P4 | 디스크 181MB | vLLM 이미지 31GB, pagefile 증가 | 재생성 가능한 파일 삭제, 실행 순서 조정 | 파일 재생성 필요 |
| 23 | P4 | 디스크 1.1GB | vLLM의 commit 메모리 | 추가 삭제 | 같음 |
| 24 | P4 | 조합 간 지연 비교 불가 | 캐시 공유 | 지연은 Phase 5에서만 보고 | 보고 범위 축소 |
| 25 | P4 | GPU 시간 과대 계산 | 경합 중에 측정 | 유휴 단가 × 횟수 | 비용 수정 |
| 26 | P4 | router 결과가 좋아 보임 | 약한 기준선 | 고정 조합 상한, AUC 분석 추가 | **결론이 바뀜** |
| 27 | P4 | 그래프의 혼합 선이 틀림 | 로그 축에 직선 | 점을 촘촘히 찍어 다시 그림 | 해석 보정 |
| 28 | P5 | router를 불러오지 못함 | `__main__` 클래스 피클 | 패키지로 이동 | 없음 |
| 29 | P5 | fbench 파싱 실패 | 공백 개수 | 정규식 수정 | 없음 |
| 30 | P5 | 잘못된 요청이 500 | 입력 검증 없음 | 기록만 함(미수정) | 남은 문제 |
| 31 | P6 | MCP import 실패 | mcp 2.x에서 이름 변경 | `MCPServer` | 없음 |

**가장 중요한 교훈 세 가지**:

1. **보고된 사용량을 그대로 믿지 말아야 합니다.** API가 reasoning 토큰을 0으로 보고해도 모델은 생각하고 있었습니다. 출력 토큰 수와 실제 텍스트 양을 비교하는 감시가 필요합니다.
2. **기준선이 결론을 정합니다.** 처음에는 router가 "항상 최고 config"를 쉽게 이겨 성공처럼 보였습니다. 고정 config 조합 상한과 비교하자 이득이 없다는 사실이 드러났습니다.
3. **측정 환경 자체가 오염원일 수 있습니다.** `localhost` 45ms, 질의 문법 오해석, GPU 경합, 캐시가 지연을 가리는 문제 모두, 발견하지 못했다면 결과표가 틀렸을 것입니다.

---

## 12. 비용

### 단계별

| 단계 | API 비용 (USD) | 계획 배분 | 유료 호출 | 캐시 적중 |
|---|---:|---:|---:|---:|
| P0 API 확인 | 0.00 | - | 5 | 1 |
| P2 agent와 judge | 1.08 | 8 | 1,642 | 5 |
| P3 verifier | 0.16 | 5 | 894 | 301 |
| P4 router grid | 9.04 | 11 | 12,469 | 11,658 |
| P5 interleaving A/B | 0.09 | 3 | 946 | 0 |
| P5/P6 서빙 데모 | 0.00 | - | 10 | 45 |
| **합계** | **10.37** | **30** | 15,966 | 12,010 |

### 모델별

| 모델 | 비용 (USD) | 유료 호출 | 입력 토큰 | 출력 토큰 |
|---|---:|---:|---:|---:|
| gpt-5-mini (judge, 실패 분류) | 3.92 | 2,596 | 7,396,683 | 1,034,114 |
| claude-sonnet-5-5 | 3.61 | 471 | 1,242,703 | 112,349 |
| claude-haiku-5-5 | 0.94 | 1,778 | 5,135,216 | 853,380 |
| gemini-2.5-flash | 0.90 | 947 | 1,497,597 | 179,921 |
| gemini-2.5-flash-lite (verifier, A/B 사용자) | 0.62 | 8,447 | 4,916,558 | 318,776 |
| deepseek-v4.1-flash (두 번째 judge) | 0.39 | 336 | 892,042 | 471,115 |
| Qwen2.5-7B (로컬) | 0 | 1,391 | 2,057,184 | 125,142 |

이 표는 `results/tables/cost.md`와 같습니다.

### 해석

- **예산의 35%만 썼습니다.** 가장 큰 항목은 judge(38%)와 sonnet 상위 조합(35%)입니다.
- **판단 근거**: 계획대로 대량 실행 전에 10개로 비용을 측정했고, 측정값을 근거로 판단했습니다. sonnet은 측정 결과 $4.2로 추정되어 grid에 포함했습니다.
- **버려진 비용**: 숨은 thinking 버그로 버린 실행이 약 $1.8입니다(P4 $1.44, P2 haiku 1차 $0.37).
- **캐시 효과**: 캐시 적중이 12,010회였습니다. grid의 verifier-on이 off 초안을 재사용하고 같은 질문의 decompose를 공유한 덕분에, 같은 실험을 다시 돌려도 비용이 거의 들지 않습니다.
- **산정 방식**: 비용은 기록된 토큰 × Letsur 공시 가격으로 낸 추정치이며 청구서가 아닙니다. 로컬 GPU 작업은 API 비용에 포함하지 않았고, router 분석에서만 $0.30/h 대리 비용으로 넣었습니다.

---

## 13. 한계

1. **사람 라벨이 없습니다.**
   - judge는 다른 계열 judge와의 일치도(quadratic kappa 0.71)로, verifier는 SciFact와 verifier 간 일치도(NLI 대 LLM kappa 0.48)로만 검증했습니다.
   - 두 judge가 같은 방향으로 틀릴 가능성은 배제할 수 없습니다.
2. **실패 유형 분류는 LLM(gpt-5-mini)이 했습니다.** "verifier 오판 62%"라는 결론도 그 분류기의 판단입니다.
3. **연구 질문 48개**는 이 프로젝트용으로 직접 만든 것이며, 독립 평가자의 검토를 거치지 않았습니다.
4. **verifier-on 조합의 citation 지표는 낙관적입니다.** 답을 가지치기한 verifier와 같은 계열로 쟀기 때문입니다.
5. **표본이 작습니다.** 108문항이고, router 신뢰구간은 같은 108문항을 다섯 번 나눈 것이라 독립 표본이 아닙니다.
6. **judge의 천장 효과**: haiku가 99% 통과해 상위 조합끼리 구분하는 힘이 약합니다.
7. **측정 환경이 한정적입니다.** Windows 호스트 하나(Docker Desktop/WSL2)에서 쟀습니다. 다중 노드나 다른 하드웨어에서는 수치가 다를 것입니다.
8. **A/B는 LLM 사용자를 쓴 시뮬레이션입니다.** 질의별 qrels 일치는 70~76%입니다.
9. **GPU 대리 비용은 가정입니다.** $0.30/h는 대여 가격을 가정한 값이고, 로컬 LLM 시간은 동시성을 나눠 근사했습니다.
10. **ES와의 비교에는 응답 크기 차이가 있습니다.** Vespa는 제목을 포함한 요약을, ES는 id만 반환했습니다.

---

## 14. 다음에 할 일

1. **claim 단위 검증.** 문장을 원자 claim으로 나누고, 여러 인용이 함께 뒷받침하는 경우를 처리하고, 메타 문장 필터를 넣습니다. 이번에 찾은 가장 큰 오류원(verifier 오판 62%)을 직접 겨냥합니다.
2. **verifier 교체.** loop의 verifier를 NLI → 로컬 Qwen cascade로 바꾸고(F1 0.84 대 0.79, API 비용 $0), 전략은 삭제만 하는 방식으로 바꿉니다.
3. **검색 시점 신호로 라우팅.** 질문 텍스트 대신 1차 검색의 점수 차이, 관련 초록 수, 하위 질의 수를 feature로 씁니다. 그리고 고정 조합 상한과 다시 비교합니다.
4. **citation을 반영하는 judge.** judge가 citation precision을 거의 반영하지 않으므로, 통과 기준에 citation 조건을 넣거나 judge 프롬프트를 보강합니다.
5. **서빙 개선.** 임베딩과 rerank를 micro-batching하고, worker를 늘리고, Vespa 안 embedder를 검토합니다. 잘못된 입력에는 4xx를 반환합니다.
6. **Vespa BM25 개선.** 긴 질의에서 linguistics 설정을 ES analyzer에 맞추거나, 질의 유형별로 weakAnd와 OR을 나눠 씁니다.
7. **라벨 확보.** 예산이 생기면 사람이나 전문가 라벨을 붙여, 일치도 수치를 실제 타당도 수치로 바꿉니다.

---

## 15. 파일 지도와 재현 방법

### 주요 파일

| 경로 | 내용 |
|---|---|
| `src/citeroute/llm.py` | 단일 LLM client |
| `src/citeroute/search/` | 임베딩, feed, Vespa client (`clean_query`, rank profile 호출) |
| `src/citeroute/agent/agent.py`, `verified.py` | agent와 verifier loop |
| `src/citeroute/verify/` | NLI, LLM, cascade verifier, ALCE checker |
| `src/citeroute/eval/` | 검색 지표, judge |
| `src/citeroute/router/router.py` | router, 규칙 기준선, 배포용 클래스 |
| `src/citeroute/serve/app.py` | FastAPI와 지표 |
| `src/citeroute/mcp/server.py` | MCP 서버 |
| `vespa/app/` | Vespa schema와 services.xml |
| `monitoring/` | Prometheus 설정, Grafana provisioning과 대시보드 |
| `config/` | 가격, 분할, 검색 설정, 평가셋, 연구 질문 |
| `scripts/` | 실행 스크립트 (아래 재현 순서 참고) |
| `results/tables/` | 결과 표 (스크립트가 생성) |
| `results/figures/` | router 곡선, 부하 그래프 |
| `results/retrieval/`, `verifier/`, `router*/`, `ab/`, `loadtest/`, `incremental/`, `monitoring/` | 단계별 원본 결과 JSON |
| `runs/` | agent와 grid 실행 기록 (커밋 안 함. `archive_v1_adaptive_thinking/`에 버그 실행 보관) |

### 재현 순서

```
# 환경
uv venv --python 3.11 .venv && uv pip install -e . torch sentence-transformers transformers fastapi uvicorn prometheus_client mcp ...
# .env에 LETSUR_GATEWAY_URL, AI_GATEWAY_TOKEN 설정

# 데이터와 색인
python scripts/download_data.py
python -m citeroute.data.prepare litsearch scidocs scifact arxiv
docker compose up -d vespa              # vespa/app을 zip으로 묶어 :19071 prepareandactivate에 POST
for s in litsearch scidocs scifact arxiv; do python -m citeroute.search.embed $s; python -m citeroute.search.feed $s; done

# Phase 1
bash scripts/tune_dev.sh && bash scripts/tune_dev2.sh && bash scripts/final_retrieval.sh
docker compose --profile es up -d elasticsearch
python scripts/es_bm25.py index && python scripts/es_bm25.py add-arxiv
python scripts/es_bm25.py eval --bench litsearch --tag _fullcorpus

# Phase 2, 3
python scripts/build_evalset.py
python scripts/run_agent.py --model claude-haiku-5-5 --method hybrid_linear --split all --judge --judge2
python scripts/eval_verifier.py tune && python scripts/eval_verifier.py eval --llm gemini-2.5-flash-lite
python scripts/judge_agreement.py && python scripts/verifier_agreement.py

# Phase 4
bash scripts/run_grid_all.sh                       # API 모델 먼저, 그다음 vLLM을 켜고 로컬 모델
python scripts/run_grid.py --llms haiku --retrievals hybrid --strategy delete
python scripts/analyze_grid.py && python scripts/analyze_grid.py --strategy
python scripts/failure_taxonomy.py runs/grid/hybrid__haiku__off.jsonl runs/grid/hybrid__local__off.jsonl runs/grid/hybrid__flash__off.jsonl runs/grid/rerank__sonnet__off.jsonl --n 160
python scripts/run_router.py --bar 4 && python scripts/run_router.py --bar 5 --tag _bar5 && python scripts/run_router.py --bar 4 --trust-cp 0.8 --tag _trust
python scripts/router_vs_hull.py && python scripts/router_auc.py && python scripts/escalation_router.py

# Phase 5, 6
bash scripts/loadtest_all.sh && python scripts/loadtest_report.py
python scripts/incremental_index.py --max 200
python scripts/interleave_ab.py --a hybrid_linear --b hybrid_rerank --queries litsearch_test --sources litsearch
bash scripts/serve.sh                              # 다른 터미널에서
python scripts/monitoring_demo.py && python scripts/test_mcp.py

# 표와 비용
python scripts/make_tables.py && python scripts/cost_report.py --markdown
```

LLM 응답은 `cache/llm.sqlite`에 캐시되므로, 같은 호출을 다시 하면 비용 없이 재사용됩니다(이 파일은 커밋하지 않음).
