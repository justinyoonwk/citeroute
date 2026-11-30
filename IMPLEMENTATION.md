# 구현 기록: 설계 결정, 실패한 시도, 바꾼 이유

이 문서는 시스템을 어떻게 만들었는지, 무엇이 안 됐는지, 각 변경을 왜 했는지 기록합니다.

- 모든 수치의 출처는 `results/`에 있는 파일입니다.
- 아키텍처부터 결과까지 전체 흐름은 `docs/REPORT.md`에 정리했습니다.

## 1. 인프라

### Vespa schema 하나에 corpus 네 개

각 벤치마크의 qrels는 자기 corpus를 가리킵니다. 그래서 다음 네 corpus를 `paper` 문서 타입 하나에 `source` 속성으로 구분해 색인했습니다.

| corpus | 문서 수 |
|---|---:|
| arXiv cs.* | 1,040,522 |
| LitSearch | 64,183 |
| SciDocs | 25,657 |
| SciFact | 5,183 |

벤치마크 질의에는 모두 `source contains "<벤치마크>"` 조건을 붙입니다. 이렇게 하면 배포 하나로 평가와 agent를 모두 서빙하면서도 qrels가 그대로 유효합니다.

부작용으로, BM25의 IDF 통계가 벤치마크 corpus만이 아니라 114만 문서 전체에서 계산됩니다. 엔진을 비교할 때 이 점이 중요해지며, 2장에서 다룹니다.

### 임베딩은 Vespa 밖에서

- **문서 임베딩**: Python에서 GPU로 bge-small-en-v1.5를 써서 만들었습니다. arXiv 초록 104만 편에 506초가 걸렸습니다(약 2,050 문서/초). 길이순으로 정렬해 같은 batch 안의 padding을 비슷하게 맞췄습니다.
- **feed**: 벡터는 bfloat16 hex 문자열로 Vespa에 보냅니다. JSON float로 보내면 문서당 약 3KB인데, hex 문자열은 1,536자입니다. 컨테이너 안의 `vespa-feed-client`로 104만 arXiv 문서를 565초에 feed했고 오류는 0건이었습니다.
- **질의 임베딩**도 Python에서 하므로, 지연을 임베딩, Vespa, rerank 단계로 나눠 볼 수 있습니다. 서빙만 생각하면 Vespa 안의 embedder가 더 깔끔하지만, 그러면 단계별 분해가 보이지 않습니다.

### 측정을 오염시킬 뻔한 Windows 특유의 문제

| 문제 | 증상 | 해결 |
|---|---|---|
| Python `requests`로 `localhost` 호출 | Vespa로 보내는 POST가 매번 55ms 걸렸습니다(curl은 6ms). | `127.0.0.1`을 쓰니 12ms가 됐습니다. 고치지 않았다면 이 프로젝트의 모든 지연 수치가 약 45ms씩 부풀었을 것입니다. |
| 원문 질의 텍스트 안의 Vespa 질의 문법 | 첫 최종 실행이 `*`(prefix 문법)가 든 SciDocs 질의에서 멈췄습니다. SciDocs test 질의 1,000개 중 251개에 `:`가 있는데, Vespa는 이를 `field:term`으로 읽습니다. | `clean_query()`가 `*`와 `:`를 제거합니다. 최종 수치는 모두 다시 돌렸고, 멈춘 실행의 로그는 `logs/final_retrieval_run1_crashed.log`에 남겼습니다. |
| SciDocs 초록 안의 제어 문자 | 문서 3개가 HTTP 400으로 거부됐습니다. | 전처리에서 코드 포인트 0x00~0x1F를 제거했습니다. |
| Windows commit 한도(pagefile) | grid 프로세스에서 두 번째 cross-encoder를 올리다 `os error 1455`로 실패했습니다. 따로 띄운 NLI 프로세스는 16GB가 비어 있다고 나오는데도 CUDA OOM이 났습니다. | grid 동안 Elasticsearch를 멈추고, GPU 프로세스는 한 번에 하나만 돌렸습니다. WDDM에서는 GPU 할당도 시스템 commit을 차지합니다. |
| 빈 환경 변수 | Windows에서는 `CUDA_VISIBLE_DEVICES=""`가 무시됩니다. | `-1`을 씁니다. |
| Docker 이미지 pull 멈춤 | vLLM pull이 28개 layer 중 27개에서 네트워크가 쉬는 채로 멈췄습니다. | pull을 종료하고 다시 받았습니다(완료된 layer는 재사용됨). |
| 디스크 | vLLM 이미지, 모델, Vespa 인덱스 때문에 여유 공간이 81GB에서 15GB로 줄었습니다. | 계속 감시했습니다. 지울 경우에도 이 프로젝트에서 만든 파일만 대상으로 했습니다. |

## 2. 검색 (Phase 1)

### dev에서만 튜닝

튜닝에는 LitSearch dev(179개)와 SciFact dev(BEIR train qrels, 400개)를 썼습니다. SciDocs는 dev 분할이 없어서 어떤 결정에도 쓰지 않았습니다. 결정한 내용은 다음과 같습니다.

- **hybrid_linear 가중치**: wl = 0.3. dev 평균 nDCG@10이 0.3에서 0.6506, 0.2에서 0.6507로 동률이어서 schema 기본값을 유지했습니다.
- **reranker**:
  - LitSearch dev 점수는 bge-reranker-v2-m3 0.560, bge-reranker-base 0.513, ms-marco-MiniLM-L-6 0.487이었습니다. bge-reranker-base는 SciFact dev에서도 이득이 없었습니다.
  - 상위 20개만 rerank해도 LitSearch dev에서는 상위 50개와 같았고(0.567 대 0.564), SciFact dev에서는 더 좋았습니다(0.773 대 0.759). 비용은 약 절반입니다.
  - reranker 앞단의 1차 검색은 RRF가 아니라 hybrid_linear입니다.

### test 결과와 해석

전체 표는 `results/tables/retrieval.md`에 있습니다.

- **hybrid linear 결합은 세 벤치마크 모두에서 두 단일 검색기를 이겼습니다.**
  - RRF는 일관되게 linear 결합보다 낮았습니다: LitSearch 0.502 대 0.510, SciFact 0.700 대 0.727, SciDocs 0.196 대 0.205.
  - RRF는 순위만 쓰고 점수 차이는 버립니다. 이 데이터에서는 정규화한 BM25 점수와 dense 점수 자체가 쓸모 있는 정보였습니다.
- **cross-encoder는 관련성 벤치마크 두 곳에서 도움이 됐고 SciDocs에서는 해가 됐습니다.**
  - 변화: LitSearch 0.510 → 0.535, SciFact 0.727 → 0.752, SciDocs 0.205 → 0.191.
  - SciDocs 라벨은 주제 관련성이 아니라 인용 관계와 함께 본 링크입니다. 그래서 관련성 reranker가 엉뚱한 목표를 최적화합니다.
  - reranker는 항상 이득이 아니라, 워크로드마다 따로 판단할 문제입니다.
- **reranker는 GPU에서 질의당 94ms가 듭니다**(유휴 상태의 평균, 상위 20개). hybrid 검색 지연의 약 4배입니다.

### Vespa BM25 대 Elasticsearch BM25

예상하지 못한 부정적 결과였습니다. 두 엔진에 같은 114만 문서를 넣었을 때의 결과는 다음과 같습니다.

| 엔진 | LitSearch test nDCG@10 | LitSearch test R@100 | SciFact test nDCG@10 |
|---|---:|---:|---:|
| Elasticsearch | 0.435 | 0.784 | 0.665 |
| Vespa | 0.407 | 0.644 | 0.644 |

ES에 벤치마크 문서 9.5만 개만 넣었을 때는 LitSearch에서 0.444, 0.797이었습니다. corpus가 커져도 IDF는 조금만 변한다는 뜻입니다.

Vespa에서 dev ablation을 했습니다.

| 변형 | LitSearch dev R@100 | SciFact dev nDCG@10 |
|---|---:|---:|
| weakAnd (기본값) | 0.654 | 0.665 |
| exact OR (`type=any`) | 0.707 | 0.627 |
| weakAnd + stopword 제거 | 0.678 | 0.662 |
| weakAnd `{targetHits:1000}` | 0.654 | 0.665 (완전히 같음. 이 질의 형식에서는 annotation이 적용되지 않았음) |
| ES english analyzer | 0.736 | 0.663 |

해석:

- **weakAnd 가지치기가 긴 질의의 깊은 recall을 잃습니다.**
  - LitSearch 질의는 "Are there any research papers on ..." 같은 긴 자연어 문장입니다.
  - exact OR로 바꾸면 ES와의 recall 차이를 절반쯤 메웁니다.
  - 하지만 SciFact에서는 오히려 떨어집니다. SciFact에서는 여러 단어가 함께 맞는 문서를 은근히 우대하는 weakAnd의 성질이 도움이 되기 때문입니다.
- **나머지 차이는 analyzer에서 옵니다.** ES의 english analyzer는 stopword를 지우고 Porter stemming을 씁니다.
- **설정은 바꾸지 않았습니다.** test 수치를 이미 보고한 뒤라 weakAnd를 유지했습니다. 해결책은 질의 유형별로 방식을 고르거나, Vespa linguistics 설정을 ES와 맞추는 것이며, 다음 할 일로 남겼습니다.

## 3. Agent와 judge (Phase 2)

- **agent 흐름**:
  1. 질의를 1~3개 하위 질의로 분해합니다.
  2. 검색합니다.
  3. 결과가 충분한지 확인하고, 부족하면 질의를 최대 2개 더 추가합니다.
  4. 초록 최대 10개를 근거로 [n] citation을 단 답을 씁니다.

  모든 LLM 호출은 `llm.call`을 거치며, 이 함수가 토큰과 추정 비용을 기록합니다.
- **토큰 한도**: 첫 파일럿에서 답이 700토큰에서 잘렸습니다. 답변 한도를 1,200으로, 충분성 확인 한도를 400으로 올렸습니다.
- **gemini-2.5-flash의 thinking**: 기본 설정에서는 두 문장짜리 답에도 reasoning 토큰을 약 760개 써서 비용이 12배였습니다. `reasoning: minimal`로 돌려 haiku, Qwen처럼 thinking 없는 모델로 맞췄습니다.
- **두 번째 judge의 응답 잘림**: deepseek-v4.1-flash가 reasoning에 2,500토큰을 다 써서 답변 108개 중 5개에서 JSON을 내지 못했습니다. 지금은 6,000토큰으로 재시도하고, 잘린 JSON에서도 점수를 복구합니다.
- **LitSearch 정답 매칭**: LitSearch 정답 논문 중 상당수는 arXiv 레코드로도 존재합니다. agent가 제목으로 중복을 제거할 때 arXiv 사본을 남기는 경우가 많았습니다. id로만 매칭하면 passage 안 정답 recall이 27.5%였고, id 또는 정규화한 제목으로 매칭하면 47.5%였습니다. 분석에는 제목 매칭을 씁니다.
- **judge 검증**: 사람 라벨 없이, 계열이 다른 두 judge의 일치도(답변 216개)로 확인했습니다. 사람과의 일치도가 아니므로 한계로 둡니다.

### claude-haiku-5-5의 숨은 adaptive thinking: 비용이 가장 컸던 버그

verifier-on grid 결과가 이상해 보였기 때문에 발견할 수 있었습니다.

**본 증상**

- verifier loop를 켜자 haiku의 judge 점수가 4.41에서 3.68로 떨어졌고, citation recall은 거의 움직이지 않았습니다.
- loop는 뒷받침되는 문장만 남기므로, 가지치기 후 recall은 1에 가까워야 정상입니다.
- 검증한 답변 108개 중 20개가 빈 답이었습니다.

**원인을 찾은 과정**

1. 한 사례(ls0079)를 단계별로 재현해 보니 revise 호출이 빈 문자열을 반환했습니다.
2. 그 호출의 Responses API 원본 응답은 `status: incomplete`, `incomplete_details: max_output_tokens`, 출력 1,200토큰이었고, reasoning 항목 뒤의 메시지가 비어 있었습니다.
3. haiku-5-5는 기본값으로 adaptive thinking을 합니다. 실제로 생각을 했는데도 usage에는 `reasoning_tokens: 0`으로 보고됩니다.
4. 같은 프롬프트를 비교했습니다. `reasoning: minimal`에서는 출력 291토큰에 124단어였고, 기본 설정에서는 1,215토큰에 154단어였습니다.

**영향**

- verifier를 끈 실행에서도 haiku 답변 108개 중 15개가 1,200토큰 예산을 다 써서 일부가 잘렸습니다.
- 숨은 thinking 때문에 출력 토큰 비용이 약 3배가 됐습니다.
- verifier loop가 빈 수정본을 가지치기해 빈 답을 돌려줬습니다.

**수정**

1. 모든 생성 모델을 `reasoning: minimal`로 돌립니다. gemini-2.5-flash는 같은 이유로 이미 그렇게 하고 있었습니다.
2. client가 텍스트가 빈 `incomplete` 응답을 감지하면, 비용을 낸 호출을 기록한 뒤 토큰 예산을 2.5배로 늘려 한 번 재시도합니다.
3. verifier loop는 빈 답을 반환하지 않습니다. 수정본이 비면 첫 초안을 가지치기하고, 검증할 수 있는 문장이 하나도 없으면 그 사실을 명시적으로 답합니다.

**수치 변화**: haiku agent의 judge 점수는 4.45에서 4.65로 올랐고, 질의당 비용은 $0.00108에서 $0.00089로 내렸습니다. haiku, sonnet, verifier-on 실행은 모두 다시 돌렸습니다. 문제가 있던 실행은 `runs/archive_v1_adaptive_thinking/`에 보관했습니다.

**교훈**: 출력 토큰 수가 눈에 보이는 텍스트 양과 맞지 않는다면 그 자체가 신호입니다. `reasoning_tokens`만 보지 말고, 모델별로 출력 토큰당 단어 수도 추적해야 합니다.

## 4. Verifier (Phase 3)

- **임계값은 SciFact train claim으로 정하고 dev로 보고합니다.** test 라벨이 공개되지 않았기 때문입니다. SciFact에는 "partial" 라벨이 없어서 주 지표는 이진 분류이고, partial은 뒷받침 안 됨으로 셉니다.
- **cascade 구간**: p(entail)이 0.02 이하이거나 0.99 이상이면 NLI가 혼자 판정합니다. train에서 이런 경우가 전체 쌍의 69%였고 정확도는 91%였습니다. 나머지는 gemini-2.5-flash-lite에 보냅니다.
- **NLI 모델의 CPU 대체 경로**는 Windows에서 segfault가 났습니다. 그래서 verifier 검증 샘플은 grid가 끝난 뒤 GPU에서 만들었습니다.
- **512토큰 NLI 모델로 계산하는 ALCE 지표**: 인용한 초록을 모두 이어 붙이면(concat) 입력에 들어가지 않습니다. 그래서 phi(concat)을 any(phi(c_i)) OR phi(각 초록을 120단어로 자른 뒤 이어 붙인 것)으로 근사했습니다.

### 측정 결과로 바뀐 것

- **부분 지지 라벨**: SciFact에 이 라벨이 없어서 SciFact 기준 verifier 지표는 이진입니다. agent loop는 세 가지 라벨을 쓰며, "partially" 문장은 재검색하고 그래도 뒷받침되지 않으면 지웁니다.
- **재검색과 수정 대 삭제**: hybrid/haiku에서 재검색과 수정은 단순 삭제보다 API 비용이 2배였습니다(질의당 $0.00202 대 $0.00113). 얻은 것은 judge 점수 +0.03과 citation recall +0.02였고, citation precision은 0.02 잃었습니다. 다시 한다면 삭제만 하는 방식을 기본으로 하겠습니다.
- **가장 큰 오류원은 verifier입니다.**
  - verifier가 걸러낸 문장 160개를 gpt-5-mini로 분류하니, 62%는 인용한 초록이 실제로 그 문장을 뒷받침하는 경우였습니다.
  - 주로 두 가지 패턴입니다.
    1. 초록들 자체에 대한 메타 문장("어느 초록도 ...를 비교하지 않는다").
    2. 문장의 각 부분이 서로 다른 인용에서 온 경우. (문장, 초록) 쌍을 하나씩 보면 모두 실패하고, 512토큰 concat 근사는 이어 붙인 조합을 잘라 버립니다.
  - 결과적으로 가지치기가 맞는 내용을 지우고, judge의 completeness 점수가 0.3~0.5 떨어집니다. MCP 데모에서는 최신 동향 질문 하나에 "검증할 수 있는 문장이 없다"는 답이 나왔습니다.
  - 다음에 시도할 해결책은 검증 전에 claim을 분해하는 것(문장을 원자 claim으로 나누고 각각을 자기 인용과 대조)과 메타 문장 필터입니다. 이번에는 하지 않았습니다.
- **로컬 7B 모델이 저가 API 모델보다 검증을 잘합니다.** grid 이후 SciFact dev에서 측정한 결과, NLI → Qwen2.5-7B cascade의 F1은 0.842로 NLI → flash-lite의 0.794보다 높았고 API 비용은 $0입니다.

## 5. Router (Phase 4)

### grid 설계

- **20개 조합 × 108문항**: 모든 답변을 gpt-5-mini가 채점하고 citation checker로 검사했습니다.
  - {bm25, hybrid, rerank} × {로컬, haiku, flash} × verifier {off, on}
  - 상위 조합으로 sonnet + rerank의 off와 on을 추가했습니다.
- **비용 산정**: 답변 하나의 비용 = 기록된 토큰에 API 공시 가격을 곱한 값(캐시와 무관) + GPU 초 × $0.30/h. GPU 초에는 다음이 들어갑니다.
  - 로컬 LLM 시간: 호출마다 지연을 그 시점에 동시에 처리 중이던 로컬 요청 수의 평균으로 나눈 값
  - 검색당 임베딩과 rerank 비용: 유휴 GPU에서 잰 값(10ms, 94ms)
  - verifier 호출당 NLI 시간(17.2ms)

### 실행하며 생긴 문제

1. **첫 grid 실행이 너무 느렸습니다.** 질의당 API 호출 8개가 순차로 일어나, (검색, LLM) 쌍 하나에 약 17분이 걸렸습니다. worker 12개로 다시 시작했습니다.
2. **빈 초안 하나에서 난 KeyError가 프로세스 전체를 죽였습니다.** 고쳤고, 이제 실패는 질의 단위로 격리됩니다.
3. **숨은 adaptive thinking**(3장) 때문에 검증한 haiku 답변의 20%가 빈 답이었습니다. 영향받은 실행은 모두 다시 돌렸습니다.
4. **vLLM의 GPU 예약이 Windows commit 메모리를 차지했습니다.**
   - pagefile이 32GB까지 커지고, 디스크 여유가 1GB까지 떨어지는 일이 두 번 있었습니다.
   - grid 순서를 바꿔, vLLM을 끈 채 API 모델을 먼저 돌리고 로컬 모델을 마지막에 돌렸습니다.
   - 실행을 살리기 위해 재생성 가능한 프로젝트 파일을 지웠습니다. 지운 파일은 처리를 마친 arXiv 원본 parquet, LitSearch corpus 원본 parquet, 쓰지 않는 HF 모델 3개, `data/emb/arxiv.npy`, `data/processed/docs_arxiv.jsonl`이며, 모두 스크립트로 다시 만들 수 있습니다.

### 결과와 해석

- **천장 효과가 있습니다.** 통과 기준을 judge 4점 이상으로 하면 haiku가 질의당 $0.00089에 99% 통과합니다. "항상 최고 config"를 이기는 것은 의미가 없습니다.
  - 그래서 router를 아무 두 고정 config를 무작위로 섞었을 때의 상한(hull)과 비교했습니다.
  - 이 상한은 결과를 보고 사후에 고른 것이라 엄격한 기준선입니다.
- **router는 통과율이 높은 구간에서 이 상한과 비슷했고**(p\*=0.9에서 0.900 대 0.908, p\*=0.99에서 0.996 대 0.991), **비용이 낮은 구간에서는 그보다 낮았습니다.**
- **이유**: 질의 feature로 config별 통과 여부를 예측한 held-out AUC가 0.42~0.63입니다. 질문 텍스트만으로는 Qwen-7B가 그 질문을 처리할 수 있을지 알 수 없습니다.
- **통과 기준을 더 엄격하게 하거나 citation 조건을 넣어도 결론은 같았습니다**(기준 5점: 0.622 대 상한 0.658, 신뢰 기준: 0.759 대 0.810).
- **escalation 라우팅**:
  - 답을 만든 뒤의 신호(로컬 초안의 verifier citation recall)는 예측력이 더 좋았습니다(AUC 0.69).
  - 하지만 이 가격대에서는 초안을 검증하는 비용이 haiku를 부르는 비용과 비슷합니다.
  - 그래서 항상 haiku를 쓰는 쪽이 escalation보다 낫습니다.
- **제품 관점의 결론**:
  - 현재 가격에서는 저가 API 모델과 hybrid 검색이 기본값입니다.
  - 추가 비용은 verifier 단계에만 쓰고, 그 가치는 judge의 overall 점수가 아니라 citation 지표로 판단해야 합니다.
  - 라우팅은 강한 모델이 훨씬 비싸면서 측정상 확실히 좋을 때만 씁니다.

## 6. 서빙과 운영 (Phase 5)

### 부하 테스트

- 두 수준에서 쟀습니다. 엔진 수준은 컨테이너 안에서 돌린 vespa-fbench, API 수준은 FastAPI 서비스에 open-loop 클라이언트로 보낸 요청입니다.
- **open-loop 방식이 중요합니다.** closed-loop 클라이언트였다면, hybrid는 80 QPS, rerank는 12 QPS에서 지연으로 드러난 큐잉이 보이지 않았을 것입니다.
- **병목**(서버 쪽 단계별 시간으로 분해):
  - **BM25**: 엔진이 병목입니다. content node 하나에서 약 290 QPS로 포화합니다.
  - **Hybrid**: Python worker 하나 안의 GPU 락 뒤에서 질의 임베딩이 줄을 섭니다. 80 QPS에서 임베딩은 15ms에서 451ms로 늘었고, Vespa는 약 50ms를 유지했습니다.
  - **Rerank**: cross-encoder가 처리량을 약 9 QPS로 묶습니다.
- **다음 단계**: 요청 사이에서 임베딩과 rerank를 묶어 처리(micro-batching)하고 worker를 늘립니다.

### 그 밖의 구성 요소

- **API는 compose가 아니라 호스트에서 실행합니다.** CUDA와 torch가 든 이미지는 약 10GB가 필요한데, 디스크에 그만한 공간이 없었습니다. `scripts/serve.sh` 한 번으로 compose 서비스와 API가 함께 뜹니다.
- **증분 색인**: 운영 중인 인덱스에 /document/v1로 PUT합니다. PUT부터 검색 가능해지기까지 p50 11.6ms였습니다. 두 번째 실행에서는 새 논문이 없어 상태 파일이 동작함을 확인했습니다.
- **모니터링**: 작은 문제 하나를 발견했습니다. 잘못된 `method`를 보내면 4xx가 아니라 HTTP 500이 나옵니다. 실패 요청 로그에는 남지만, 원래는 입력 검증 오류로 처리해야 합니다.
- **interleaving A/B**: qrels가 있는 곳에서 시뮬레이션 사용자를 검증했습니다. 질의별로 nDCG 방향과 70~76% 일치했고, 승자도 offline nDCG와 같았습니다. arXiv 대상 agent 질문에서는 n=108에서 유의한 차이가 없었습니다.

## 7. MCP (Phase 6)

- **mcp 2.x에서 FastMCP가 MCPServer로 이름이 바뀌었습니다.** 첫 import가 실패해 `mcp.server.mcpserver.MCPServer`로 바꿨습니다.
- **서버는 API를 부르는 얇은 HTTP 클라이언트입니다.** 그래서 Claude Code나 Cursor도 다른 클라이언트와 똑같은 router, verifier, 지표를 거칩니다.
- **공식 클라이언트로 stdio 연결을 테스트했습니다**(`scripts/test_mcp.py`).

## 8. 실행 설정 조정

- **첫 grid 실행 설정이 느렸습니다.**
  - worker 6개에 LLM 동시성 8로 돌렸는데, 질의당 순차 API 호출이 약 8개라 (검색, 모델) 쌍 하나에 약 17분이 걸렸습니다.
  - worker 12개, 동시성 16으로 다시 시작했고, 끝난 행과 캐시된 LLM 호출은 재사용했습니다.

## 9. 다음에 할 일

1. **claim 단위 검증**: 원자 claim으로 나누고, 여러 인용이 함께 뒷받침하는 경우를 처리하고, 메타 문장 필터를 넣습니다. 이번에 찾은 가장 큰 오류원입니다.
2. **loop 설정 교체**: verifier를 NLI → 로컬 Qwen cascade로 바꾸고(F1 0.84 대 0.79, $0), 전략을 삭제만 하는 방식으로 바꿉니다.
3. **사람이나 전문가 라벨**: 라벨링 예산이 생기면 붙입니다. 그러면 judge와 verifier의 일치도 수치가 실제 타당도 수치가 됩니다.
4. **검색 시점 신호로 라우팅**: 질문 텍스트만 보지 말고 점수 차이, 관련 초록의 개수, 하위 질의 수를 씁니다. 그리고 다시 고정 config 상한과 비교합니다.
5. **서빙 개선**: 임베딩과 rerank를 micro-batching하고, Vespa 안 embedder를 쓰고, 긴 질의에서 Vespa BM25 linguistics를 ES analyzer에 맞춥니다.
