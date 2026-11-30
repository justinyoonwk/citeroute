# 데이터 출처 (2026-11-29 확인)

각 데이터셋의 배포 위치, 라이선스, 크기를 직접 내려받아 확인했습니다.

| 데이터셋 | 받은 곳 | 라이선스 | 확인한 내용 | 용도 |
|---|---|---|---|---|
| arXiv 메타데이터 | HF `librarian-bots/arxiv-metadata-snapshot`: parquet 11개, 2.7GB, 마지막 갱신 2026-10-27. Kaggle `Cornell-University/arxiv` JSON 덤프의 주간 미러입니다. Kaggle 원본은 API 인증이 필요해 미러를 썼습니다. | CC0 1.0 (메타데이터) | 열: id, title, abstract, authors, categories, versions, update_date 등 | agent corpus: `cs.*` 카테고리가 하나라도 있는 논문 전부 (1,040,522편) |
| LitSearch | HF `princeton-nlp/LitSearch`: `query`(597행), `corpus_clean`(논문 64,183편), `corpus_s2orc`(사용 안 함) | HF 카드에 라이선스 태그 없음 | 질의 열은 query_set, specificity, quality, corpusids입니다. query_set별 개수는 inline_acl 98, inline_nonacl 253, manual_acl 155, manual_iclr 91입니다. 관련 쌍은 639개이며, 대부분의 질의에 정답 논문이 1편입니다. | 검색 벤치마크, agent 평가 질의 |
| SciDocs | HF `BeIR/scidocs` + `BeIR/scidocs-qrels` | CC BY-SA 4.0 | 문서 25,657개, 질의 1,000개. qrel 29,928행 중 점수가 0보다 큰 것은 4,928행 | 검색 벤치마크 (test만 있고 dev 분할 없음) |
| SciFact (BEIR) | HF `BeIR/scifact` + `BeIR/scifact-qrels` | CC BY-SA 4.0 | 문서 5,183개. test qrels는 질의 300개(339쌍), train qrels는 질의 809개(919쌍) | 검색 벤치마크 (train qrels를 dev로 사용) |
| SciFact claims | `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | CC BY-NC 2.0 | claims_train / claims_dev / claims_test(test는 라벨 없음). 문장 단위로 나뉜 초록이 든 corpus.jsonl. 근거는 SUPPORT / CONTRADICT와 rationale 문장 id | citation verifier 평가 |
| ALCE | `princeton-nlp/ALCE` (MIT). Gao et al. 2023, arXiv:2305.14627 | MIT (코드) | 지표 정의만 씁니다. ALCE 자체 데이터(ASQA, QAMPARI, ELI5)는 과학 분야가 아닙니다. | citation precision / recall 정의 |

OpenAlex와 S2ORC는 쓰지 않았습니다. arXiv cs.* 초록과 벤치마크 corpus 세 개로 충분해 추가 corpus가 필요 없었습니다.

참고로 디스크 부족 때문에 arXiv 원본 parquet, LitSearch corpus parquet, 처리된 `docs_arxiv.jsonl`은 나중에 지웠습니다(DECISIONS.md). `scripts/download_data.py`와 `python -m citeroute.data.prepare`로 다시 만들 수 있습니다.

## 이 프로젝트에서 구현한 ALCE citation 지표

정의는 Gao et al. 2023의 3.3절을 따릅니다.

- **citation recall**: 문장 s와 그 인용 집합 C에 대해, C가 비어 있지 않고 C의 passage들을 이어 붙인 것이 s를 함의(entail)하면 1, 아니면 0입니다. 문장들에 대해 평균합니다.
- **citation precision**: C의 인용 c마다 따로 계산합니다.
  - 다음 두 조건을 모두 만족하면 그 인용은 불필요(irrelevant)합니다: (a) c 혼자로는 s를 함의하지 않는다. (b) 나머지 인용 C \ {c}는 s를 함의한다.
  - 문장의 recall이 1이고 인용이 불필요하지 않으면 그 인용은 1점입니다.
  - 모든 인용에 대해 평균합니다.
- **함의 판정기**:
  - ALCE는 T5-11B NLI 모델인 TRUE를 씁니다. 11B 모델은 다른 서비스와 함께 돌릴 수 없어, 이 프로젝트에서는 자체 verifier(Phase 3)를 씁니다. 그래서 수치를 ALCE 논문 수치와 바로 비교할 수 없습니다.
  - NLI 입력이 512토큰이라 이어 붙인 초록이 들어가지 않습니다. 그래서 phi(concat)을 any(phi(c_i)) OR phi(각 초록을 120단어로 자른 뒤 이어 붙인 것)으로 근사합니다.
- **부분 지지**: ALCE는 부분적으로만 뒷받침하는 인용을 불필요로 셉니다. 이 프로젝트의 verifier에는 `partially` 라벨이 따로 있는데, ALCE 방식 지표에서는 partially를 "함의 안 됨"으로 처리합니다. 부분 점수를 주는 변형 지표는 계산하지 않았습니다.
