# Data sources (verified 2026-11-29)

The prompt listed several datasets from memory. Each was checked at its current hosting location.

| dataset | where we got it | license | what we found | how it is used |
|---|---|---|---|---|
| arXiv metadata | HF `librarian-bots/arxiv-metadata-snapshot`, 11 parquet files, 2.7 GB, last updated 2026-10-27. This is a weekly mirror of the Kaggle `Cornell-University/arxiv` JSON dump. Kaggle itself needs credentials that are not on this machine. | CC0 1.0 (metadata) | columns include id, title, abstract, authors, categories, versions, update_date | agent corpus: every paper with at least one `cs.*` category |
| LitSearch | HF `princeton-nlp/LitSearch`: `query` (597 rows), `corpus_clean` (64,183 papers), `corpus_s2orc` (not used) | no license tag on the HF card | Query columns: query_set (inline_acl 98, inline_nonacl 253, manual_acl 155, manual_iclr 91), specificity, quality, corpusids. 639 relevant pairs; most queries have 1 gold paper. | retrieval benchmark; agent eval queries |
| SciDocs | HF `BeIR/scidocs` + `BeIR/scidocs-qrels` | CC BY-SA 4.0 | 25,657 docs, 1,000 queries; 29,928 qrel rows, of which 4,928 have score > 0 | retrieval benchmark (test only; no dev split exists) |
| SciFact (BEIR) | HF `BeIR/scifact` + `BeIR/scifact-qrels` | CC BY-SA 4.0 | 5,183 docs; test qrels cover 300 queries (339 pairs); train qrels cover 809 queries (919 pairs) | retrieval benchmark (train qrels used as dev) |
| SciFact claims | `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz` | CC BY-NC 2.0 | claims_train / claims_dev / claims_test (test without labels); corpus.jsonl with sentence-split abstracts; evidence with SUPPORT / CONTRADICT and rationale sentence ids | citation verifier evaluation |
| ALCE | `princeton-nlp/ALCE` (MIT); Gao et al. 2023, arXiv:2305.14627 | MIT (code) | We use the metric definitions only; ALCE's own data (ASQA, QAMPARI, ELI5) is not scientific. | citation precision / recall definition |

Not used: OpenAlex and S2ORC. The arXiv cs.* abstracts plus the three benchmark corpora were enough, so no extra corpus was needed.

## ALCE citation metrics, as implemented here

These definitions are from Gao et al. 2023, section 3.3:

- **Citation recall** of a statement s with citation set C is 1 if C is non-empty and the concatenation of the passages in C entails s. Otherwise it is 0. The score is averaged over statements.
- **Citation precision** is computed per citation c in C:
  - A citation is irrelevant if (a) c alone does not entail s, and (b) the remaining citations C \ {c} do entail s.
  - A citation scores 1 if the statement has recall 1 and the citation is not irrelevant.
  - The score is averaged over all citations.
- **Entailment judge:** ALCE uses TRUE, a T5-11B NLI model. We cannot run an 11B T5 model next to the other services, so we use our own verifier, described in Phase 3. This means our numbers are not directly comparable with ALCE's published numbers.
- **Partial support:** ALCE counts partially supporting citations as irrelevant. Our verifier has a separate `partially` label. Our ALCE-style metric maps partially to "not entailed", and we also report a soft variant.
