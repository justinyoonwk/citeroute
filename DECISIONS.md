# 결정 기록

판단한 내용을 한 줄씩 남깁니다. 형식: 날짜 | 단계 | 결정 | 이유

- 2026-11-29 | P0 | Letsur 인증은 `Authorization: Bearer` 헤더로 한다 | `cf-aig-authorization` 헤더도 200을 반환했다. Bearer가 문서상 첫 번째 방식이라 이쪽을 택했다.
- 2026-11-29 | P0 | 비용 산정은 Letsur `/v1/models`의 pricing 필드를 기준으로 하고, 단위는 USD로 가정한다 | Letsur가 가격을 제공한다. 표본 11개 모델을 확인한 결과, 두 곳에 모두 있는 모델은 OpenRouter 공시 가격과 같았다.
- 2026-11-29 | P0 | arXiv 메타데이터는 Kaggle 대신 HF 미러 `librarian-bots/arxiv-metadata-snapshot`을 쓴다 | Kaggle 원본은 API 인증이 필요하다. 미러는 같은 Kaggle 덤프(CC0)를 매주 갱신하며, 최신본은 2026-10-27이다.
- 2026-11-29 | P0 | Vespa schema는 하나만 두고 `source` 필드(arxiv, litsearch, scidocs, scifact)로 구분한다 | 각 벤치마크의 qrels는 자기 corpus를 가리킨다. source로 필터링하면 배포 하나로 모든 평가를 하면서도 qrels가 그대로 유효하다.
- 2026-11-29 | P0 | 생성 모델은 로컬 Qwen2.5-7B-Instruct-AWQ, claude-haiku-5-5, gemini-2.5-flash로 하고, judge는 gpt-5-mini, 두 번째 judge는 deepseek-v4.1-flash-1017로 한다 | judge 계열(GPT)이 모든 생성 모델과 다르다. 두 번째 judge는 네 번째 계열이라, self-preference 없이 judge끼리의 일치도를 잴 수 있다.
- 2026-11-29 | P0 | vLLM 이미지는 v0.10.1.1로 고정한다 | nightly 이미지는 CUDA 13.5용인데, 호스트 드라이버는 CUDA 12.8까지 지원한다.
- 2026-11-29 | P0 | 긴 작업은 tmux 대신 nohup과 로그 파일로 돌린다 | Windows 호스트라 tmux가 없다.
- 2026-11-29 | P1 | Vespa 질의는 localhost가 아니라 127.0.0.1로 보낸다 | 이 Windows 호스트에서 Python이 `localhost`로 POST하면 요청마다 약 45ms가 더 걸렸다(실측 55ms 대 12ms). 그대로 두면 모든 지연 수치가 오염된다.
- 2026-11-29 | P1 | arXiv corpus는 cs.* 논문 1,040,522편 전체를 연도 제한 없이 쓴다 | 계획의 100만 편 상한은 메모리 대비용이었다. Vespa가 114만 문서를 RSS 5.4GB로 감당해 자를 필요가 없었다.
- 2026-11-29 | P1 | hybrid_linear 가중치는 wl=0.3으로 한다 | LitSearch와 SciFact dev의 평균 nDCG@10이 0.2에서 0.6507, 0.3에서 0.6506으로 동률이었고 0.5는 0.6408이었다. 0.3이 schema 기본값이었다.
- 2026-11-29 | P1 | reranker는 BAAI/bge-reranker-v2-m3로 한다 | hybrid_rrf 위에서 LitSearch dev 점수가 v2-m3 0.560, bge-reranker-base 0.513, ms-marco-MiniLM 0.487이었다. SciFact dev에서는 0.757, 0.746, 0.722였다.
- 2026-11-29 | P2 | gemini-2.5-flash는 reasoning effort를 "minimal"로 돌린다 | 기본 설정에서는 두 문장짜리 답에도 reasoning 토큰을 약 760개 써서 비용이 $0.0020이었다(minimal은 $0.00016). minimal로 두면 thinking을 하지 않는 모델이 되어 haiku, Qwen과 조건이 같아진다.
- 2026-11-29 | P3 | verifier 임계값은 SciFact train으로 정하고 결과는 SciFact dev로 보고한다 | SciFact test 라벨은 공개되지 않았다. train으로 튜닝하면 dev가 깨끗하게 남는다.
- 2026-11-29 | P1 | rerank는 hybrid_linear 상위 20개에 bge-reranker-v2-m3를 적용한다 | LitSearch dev nDCG@10은 상위 20개 0.567, 50개 0.564, 100개 0.564였고, SciFact dev는 상위 20개 0.773이었다. 상위 20개는 50개와 품질이 같으면서 rerank 지연이 약 절반이다(부하 중 p50 157ms 대 293ms).
- 2026-11-29 | P1 | Vespa userQuery()에 넣기 전에 질의 텍스트에서 '*'와 ':'를 제거한다 | 첫 최종 실행이 '*'(prefix 문법)가 든 SciDocs 질의에서 중단됐다. SciDocs test 질의 1,000개 중 251개에 ':'가 있는데, Vespa는 이를 field:term 문법으로 읽는다. 최종 수치는 모두 정제한 텍스트로 다시 돌렸다. ES에는 원문을 그대로 보낸다(multi_match는 문법을 해석하지 않는다).
- 2026-11-29 | P1 | Vespa bm25는 exact OR로 바꾸지 않고 weakAnd로 두며, ES와의 차이는 발견 사항으로 보고한다 | 두 엔진에 같은 114만 문서를 넣은 LitSearch test에서 ES는 nDCG@10 0.435, R@100 0.784였고 Vespa weakAnd는 0.407, 0.644였다. dev ablation 결과는 다음과 같았다. exact OR은 R@100을 0.707로 올려 차이의 절반을 메웠지만, SciFact dev nDCG@10은 0.665에서 0.627로 떨어졌다. stopword 제거는 R@100을 0.654에서 0.678로 올렸다. weakAnd {targetHits:1000}은 효과가 없었다. test 수치를 이미 보고한 뒤라 설정은 바꾸지 않았다.
- 2026-11-29 | 운영 | grid 실행 중 디스크 여유가 181MB까지 떨어져, 다시 받을 수 있는 프로젝트 다운로드 파일만 지웠다 | Docker VHD가 33GB에서 52.6GB로 커졌다(vLLM v0.10.1.1 이미지가 압축 해제 후 31GB). pagefile도 29GB였다. 지운 파일은 이미 처리를 마친 arXiv 원본 parquet(2.7GB), LitSearch corpus 원본 parquet, 쓰지 않는 HF 모델 3개다. 여유 공간은 5.9GB로 회복했다.
- 2026-11-29 | P4 | grid는 vLLM을 끈 채 API 모델을 먼저 돌리고, 로컬 모델은 마지막에 돌린다 | vLLM이 GPU 메모리를 잡는 동안 WSL2 VM이 commit 메모리를 29.9GB 점유했다. 그 결과 pagefile이 26.8GB에서 31.8GB로 커지고 디스크 여유가 3.8GB까지 줄었다. vLLM을 멈추자 디스크 15GB가 바로 돌아왔다.
- 2026-11-29 | P5 | API(FastAPI)는 호스트에서 실행하고, Vespa, vLLM, ES, Prometheus, Grafana는 docker compose로 띄운다 | CUDA와 torch가 든 API 이미지는 약 10GB를 더 차지하는데, 디스크가 이미 181MB까지 떨어진 적이 있었다. scripts/serve.sh 한 번으로 전체가 뜬다.
- 2026-11-29 | P2/P4 | Claude 생성 모델은 모두 reasoning effort "minimal"로 돌린다. client는 내용이 빈 `incomplete` 응답을 재시도하고, verifier loop는 빈 답을 반환하지 않는다 | claude-haiku-5-5는 API가 reasoning_tokens로 보고하지 않는 숨은 adaptive thinking을 한다.<br>- 기본 설정에서는 출력 1,215토큰에 154단어, "minimal"에서는 291토큰에 124단어였다.<br>- revise 프롬프트에서는 1,200토큰을 전부 thinking에 써서 빈 메시지(status incomplete)를 반환했다. loop가 그 빈 텍스트를 가지치기한 결과, verifier를 켠 haiku 답변 108개 중 20~21개가 빈 답이 되었고 judge 점수는 4.41에서 3.68로 떨어졌다.<br>- 첫 답변 단계에서도 108개 중 15~16개가 같은 이유로 잘렸다.<br>- 이전 실행은 runs/archive_v1_adaptive_thinking/에 보관했고, haiku, sonnet, verifier-on 결과는 모두 다시 돌렸다.
- 2026-11-29 | 운영 | 로컬 grid 단계에서 디스크가 4.5GB로 떨어져 data/emb/arxiv.npy(800MB)를 지웠다 | 벡터는 이미 Vespa에 들어가 있다. 재생성은 python -m citeroute.search.embed arxiv로 하며 약 8분 걸린다.
- 2026-11-29 | 운영 | 로컬 grid 단계에서 디스크가 1.1GB로 떨어져 data/processed/docs_arxiv.jsonl(1.5GB)을 지웠다 | 이미 Vespa와 ES에 feed했다. 재생성은 scripts/download_data.py를 실행한 뒤 python -m citeroute.data.prepare arxiv로 한다.
- 2026-11-29 | P3 | grid의 verifier는 gemini-2.5-flash-lite cascade로 둔다 | grid가 이미 돌아간 뒤에야 로컬 Qwen-7B를 verifier로 측정했다. SciFact dev에서는 Qwen cascade가 더 나았지만(F1 0.842 대 0.794), 이후 실행의 권장 verifier로만 보고한다.
- 2026-11-29 | P4 | router는 단일 config뿐 아니라, 고정 config 조합으로 만든 사후 상한(hull)과도 비교한다. 통과 기준은 세 가지(judge>=4, judge==5, judge>=4이면서 verifier citation precision>=0.8)로 평가한다 | 통과 기준 4에서는 haiku 통과율이 99%라 "항상 최고 config"를 이기는 것은 의미가 없다. 공정한 질문은 질의별 라우팅이 config를 섞어 쓰는 것보다 나은가이고, 결과는 그렇지 않았다(results/router_vs_hull.json).
- 2026-11-30 | P2/P3 | judge와 verifier의 타당성은 사람 라벨 없이 자동 일치도로 확인한다 | 수작업 라벨을 만들 여력이 없었다.<br>- judge: 계열이 다른 두 judge의 일치도(답변 216개, `scripts/judge_agreement.py`)<br>- verifier: SciFact 정답 라벨, 그리고 agent 문장 80쌍에서 NLI, LLM, cascade 사이의 일치도(`scripts/verifier_agreement.py`)<br>- 사람과의 일치도가 아니므로 README와 REPORT의 한계 절에 명시한다.
