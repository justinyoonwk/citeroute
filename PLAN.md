# CiteRoute 계획 (Phase 0, 2026-11-29 작성)

이 문서는 구현 전에 세운 계획입니다. 작업 중 바뀐 내용은 DECISIONS.md에, 계획과 실제 결과의 비교는 docs/REPORT.md에 정리했습니다.

## 목표

측정 가능한 학술 검색 스택을 만듭니다. 구성은 Vespa 기반 hybrid 검색, citation을 다는 research agent, citation verifier, 비용 기반 router입니다. 각 부분마다 평가, ablation, 실패 분석을 함께 남깁니다. 유료 API 총예산은 $30입니다.

## 자원 (확인 완료)

| 항목 | 값 |
|---|---|
| GPU | RTX 3090 24GB 1장, 드라이버 572.61(CUDA 12.8). Docker 안에서도 GPU가 보임(`--gpus all` 확인) |
| RAM / CPU | 32GB / 16스레드. Docker Desktop(WSL2)에 16GB 할당 |
| 디스크 | C:에 81GB 여유 |
| OS | Windows 10. tmux가 없어 긴 작업은 Git Bash에서 `nohup ... > logs/x.log &`로 실행 |

## 데이터 (2026-11-29 확인, 자세한 내용은 docs/data.md)

| 데이터셋 | 출처 | 라이선스 | 크기 | 용도 |
|---|---|---|---|---|
| arXiv 메타데이터 | HF `librarian-bots/arxiv-metadata-snapshot` (Kaggle Cornell-University/arxiv 덤프의 주간 미러, 2026-10-27 갱신) | CC0 1.0 (메타데이터) | parquet 11개, 2.7GB | agent corpus: cs.* 초록 |
| LitSearch | HF `princeton-nlp/LitSearch` (`query`, `corpus_clean`) | HF에 라이선스 태그 없음. 연구용 평가에만 사용 | 질의 597개, 논문 약 6.4만 편(1.07만 × 6) | 검색 벤치마크, agent 평가 질의 |
| SciDocs (BEIR) | HF `BeIR/scidocs` + `BeIR/scidocs-qrels` | CC BY-SA 4.0 | 문서 25,657개, 질의 1,000개, qrels 29,928개 | 검색 벤치마크 |
| SciFact (BEIR) | HF `BeIR/scifact` + `BeIR/scifact-qrels` | CC BY-SA 4.0 | 문서 5,183개, 질의 1,109개(test qrels가 있는 질의는 300개) | 검색 벤치마크 |
| SciFact claims | `scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | CC BY-NC 2.0 | SUPPORT/CONTRADICT 근거가 달린 claim train/dev/test | verifier 평가 |
| ALCE | 정의만 사용 (Gao et al. 2023, arXiv:2305.14627, 저장소 MIT) | - | - | citation precision/recall 정의 |

corpus 결정:

- `cs.*` 카테고리가 하나라도 붙은 arXiv 논문 전부를 색인합니다.
- LitSearch, SciDocs, SciFact corpus는 같은 Vespa schema 안에 `source` 값만 달리해 넣습니다.
- 벤치마크는 `source` 필터를 걸고 평가하므로 qrels가 그대로 유효합니다.
- cs.* 논문 수는 다운로드가 끝난 뒤 셉니다. 100만 편이 넘으면 2015년 이후 논문만 남깁니다.

실제로는 1,040,522편이었고 메모리가 충분해 전부 썼습니다.

## 디렉터리 구조

```
citeroute/
  .env                    비밀값 (gitignore)
  config/                 가격, 모델 선택, 설정
  src/citeroute/
    llm.py                단일 LLM client (캐시, 재시도, 비용 기록, 예산 차단)
    data/                 arXiv, LitSearch, BEIR, SciFact 로더
    search/               Vespa 앱, feed, 질의 client, rank profile, ES 비교 기준
    agent/                research agent
    eval/                 검색 지표, judge, 평가셋 생성
    verify/               citation verifier (NLI, LLM, cascade), ALCE 지표
    router/               config 실행기, feature, router 모델, 기준선
    serve/                FastAPI 앱, 증분 색인, 지표
    mcp/                  MCP 서버
  vespa/                  Vespa 애플리케이션 패키지 (schema, services.xml)
  scripts/                실행 진입점 (각각 결과 파일을 만듦)
  results/                생성된 표와 그림 (커밋함)
  docs/                   api.md, data.md, REPORT.md
  logs/                   cost.jsonl과 실행 로그 (.gitkeep 외에는 gitignore)
  data/, cache/, runs/    원본 데이터, 임베딩, LLM 캐시 (gitignore)
  docker-compose.yml      Vespa, vLLM, ES, Prometheus, Grafana
```

## 모델

| 역할 | 모델 | 이유 |
|---|---|---|
| 임베딩 | BAAI/bge-small-en-v1.5 (384차원, 로컬 GPU) | 작고 빠르며, 크기 대비 BEIR 성능이 좋음 |
| reranker | BAAI/bge-reranker-base 또는 cross-encoder/ms-marco-MiniLM-L-6-v2 (로컬), dev에서 선택 | 실제로는 bge-reranker-v2-m3가 선택됨 |
| 로컬 LLM | Qwen2.5-7B-Instruct-AWQ, vLLM v0.10.1.1 (Docker) | 무료. 4비트라 임베딩, reranker, NLI가 쓸 GPU 메모리가 남음 |
| API LLM (저가) | claude-haiku-5-5 (100만 토큰당 $0.10 / $0.50) | 저렴하고 judge와 계열이 다름 |
| API LLM (중간, router 상위) | gemini-2.5-flash ($0.30 / $2.50) | router용 강한 생성 모델이며 judge와 계열이 다름 |
| frontier (소량만) | claude-sonnet-5-5 ($2 / $10) | 예산이 남으면 Phase 4 일부 조합에만 사용 |
| judge (주) | gpt-5-mini, reasoning effort low ($0.25 / $2.00) | GPT 계열로 모든 생성 모델(Qwen, Claude, Gemini)과 다름 |
| judge (두 번째, 일치도용) | deepseek-v4.1-flash-1017 ($0.14 / $0.56) | 네 번째 계열. judge끼리의 일치도 측정에 사용 |
| verifier NLI | DeBERTa-v3 MNLI/FEVER/ANLI checkpoint (로컬) | cascade의 무료 1단계 |
| verifier LLM 대체 | gemini-2.5-flash-lite ($0.10 / $0.40) | 저렴함. 무료 대안으로 로컬 Qwen도 측정 |
| interleaving 선호 판정 | gemini-2.5-flash-lite | 대량 판정을 싸게 처리 |
| 평가 질문 초안 | gpt-5-mini | 약 100문항이라 비용이 작음. 실제로는 직접 작성 |

## 비용 추정

각 대량 실행 전에 10~20개로 다시 측정한다는 가정입니다.

토큰 가정:

- **agent 실행**: 호출 3회, 합계 입력 약 7.5k, 출력 약 0.8k 토큰. 질의 분해, 충분성 확인, passage 약 12개에 대한 답변을 포함합니다.
- **judge 호출**: reasoning을 포함해 입력 약 5k, 출력 약 0.8k 토큰.
- **verifier 쌍**: 입력 약 500, 출력 약 50 토큰.

단위당 비용 (USD):

| 모델 | agent 실행 | judge 호출 | verifier 쌍 |
|---|---:|---:|---:|
| gemini-2.5-flash-lite | 0.0011 | 0.0008 | 0.00007 |
| claude-haiku-5-5 | 0.0012 | 0.0009 | 0.00008 |
| gpt-4.1-mini | 0.0043 | 0.0033 | 0.00028 |
| gpt-5-mini | 0.0045 (reasoning 포함) | 0.0029 | 0.00023 |
| gemini-2.5-flash | 0.0055 (reasoning 포함) | 0.0035 | 0.00028 |
| deepseek-v4.1-flash-1017 | 0.0015 | 0.0012 | 0.0001 |
| claude-sonnet-5-5 | 0.023 | 0.018 | 0.0015 |
| gpt-5.4 | 0.031 | 0.025 | 0.002 |

단계별 예상 유료 사용량:

| 단계 | 작업 | 예상 호출 | 예상 비용 | 배분 |
|---|---|---|---:|---:|
| P2 | agent 실행: 100문항 × API 2종 × 약 2회(dev 반복) | 400회 | 1.4 | |
| P2 | judge: 주 judge 답변 400개, 두 번째 judge 150개 | 550 | 1.4 | |
| P2 | 평가 질문 초안, gpt-5-mini | 10 | 0.05 | |
| P2 합계 | | | 2.9 | 8 |
| P3 | SciFact dev 쌍에 LLM verifier(LLM만, cascade), flash-lite | 2,000쌍 | 0.2 | |
| P3 | agent 안의 verifier loop: 재생성과 재채점, 100문항 × 2종 | 400회 + judge 400회 | 2.0 | |
| P3 합계 | | | 2.2 | 5 |
| P4 | 100문항 × 검색 3 × LLM 3 × verifier on/off (18개 조합, haiku와 gemini-flash 유료) | 유료 실행 1,200회 + judge 1,800회 | 10.0 | 11 |
| P4 | 선택: sonnet 1~2개 조합, 100문항 | 200 | 5.0 | P2와 P3가 배분보다 적게 들 때만 |
| P5 | interleaving 판정, flash-lite, 비교 300회 | 300 | 0.3 | 3 |
| 예비비 | | | | 3 |
| **합계 (sonnet 제외)** | | | **약 15** | **30** |

가장 큰 단일 항목은 Phase 4의 judge입니다. 측정 비용이 더 높으면 다음 순서로 줄입니다.

1. judge reasoning effort를 `minimal`로 낮춤
2. 질의 수 축소(100 → 60)
3. verifier-on 조합에서 중간 API 등급 제외

실제 사용액은 $10.37이었습니다(README 비용 절).

## 분할 (튜닝 전에 고정)

- **LitSearch**: 질의 597개를 seed 0으로 `query_set` 기준 층화해 dev 30%, test 70%로 나눕니다. 튜닝은 dev만 씁니다.
- **SciDocs와 SciFact 검색**:
  - SciFact 튜닝은 BEIR train qrels(920쌍)를 dev로 쓰고, BEIR test는 보고에만 씁니다.
  - SciDocs는 test 분할만 있어 보고에만 쓰고 튜닝하지 않습니다.
- **SciFact claims (verifier)**: test 라벨이 공개되지 않았습니다. 계획은 dev에서 임계값과 cascade 설정을 정하는 것이었지만, 실제로는 train으로 튜닝하고 dev로 보고했습니다.
- **agent 평가셋**: 고정 seed로 dev와 test를 50:50으로 나눕니다. router 결과는 test 절반과 held-out fold로 보고합니다.

## 위험과 대응

| 위험 | 대응 |
|---|---|
| 약 100만 문서와 HNSW를 Docker Desktop(16GB)의 Vespa가 감당할 메모리 | 384차원 bfloat16 벡터(약 0.8GB). 부족하면 arXiv를 2018년 이후로 줄임 |
| vLLM 이미지가 WSL2나 드라이버에서 안 돌아감 | vLLM 버전 2개를 시도하고, 안 되면 llama.cpp 서버나 HF transformers batching으로 대체. 선택은 기록 |
| vLLM과 임베딩, reranker, NLI 간의 GPU 경합 | vLLM `--gpu-memory-utilization 0.55`, AWQ 4비트. 나머지는 작은 모델 |
| judge 편향 (self-preference, 위치) | 생성 모델과 다른 계열의 judge, 또 다른 계열의 두 번째 judge, pairwise에서는 순서 무작위화와 위치 편향 확인 |
| 예산 초과 | 대량 실행 전에 10~20개로 측정, $27에서 비용 차단, 모든 호출 캐시 |
| 사람 라벨이 없음 | judge끼리, verifier끼리의 일치도로 검증하고, 사람과의 일치도가 아님을 명시 |
| LitSearch corpus와 arXiv 논문의 중복 | agent 검색은 정규화한 제목으로 중복 제거, 벤치마크 평가는 source 필터 사용 |
