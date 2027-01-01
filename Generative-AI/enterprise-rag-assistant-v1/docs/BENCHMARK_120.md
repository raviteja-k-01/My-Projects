# RAG-120 retrieval benchmark

## Result

| Group | Questions scored | Hit@10 | Hit@5 | Hit@1 | MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **All** | 108 | **93.5%** (101) | 87.0% | 59.3% | **0.70** |
| Held-out | 36 | 97.2% (35) | 94.4% | 61.1% | 0.73 |
| Development | 72 | 91.7% (66) | 83.3% | 58.3% | 0.68 |
| BM25 only, all | 108 | 76.9% (83) | 68.5% | 41.7% | 0.52 |

## Files

| File | Contents |
| --- | --- |
| `data/evaluation/rag_eval_120.jsonl` | 120 questions: 80 development, 40 held-out |
| `data/evaluation/rag120_answer_key.jsonl` | Expected answer and correct passage IDs for each question |
| `data/evaluation/rag120_retrieval_results.jsonl` | Top 20 passages returned for each question |
| `scripts/score_rag120.py` | Calculates every number above |
| `tests/test_score_rag120.py` | Fails if the published numbers stop matching the files |

```bash
python -m scripts.score_rag120            # hybrid, no API keys needed
python -m scripts.score_rag120 --keyword  # adds BM25 only; build data/bm25 first
```

Build the BM25 index offline with `python -m scripts.build_retrieval_artifacts`.

## Method

- **Questions:** 108 have an answer in the 12 policies. 12 do not, and are excluded from retrieval scores because there is no correct passage to find.
- **Answer key:** each question carries a quoted piece of evidence. Every passage containing that evidence counts as correct, as do tables and repeated text that state the same fact. The key was finalized before the held-out questions were scored. 27 of the 120 rows were also checked by hand against the source PDFs.
- **Questions needing several facts:** `correct_passages` lists one group per fact. Hit@k and MRR count the first correct passage for any fact. "All facts found" needs one from every group.
- **Retrieval:** Gemini query embedding, top 20 by vector similarity, top 20 by BM25, merged with RRF. No BM25 fallback was allowed.
- **Vector search:** development rankings came from Qdrant. Held-out rankings used exact cosine search over an exported copy of the same 1,985 vectors. Three development questions were re-run that way first and had to match the saved Qdrant top 10 in at least 9 of 10 passages.

## Known misses

Seven answerable questions had no correct passage in the top 10: E012, E035, E093, E094, E098, E099 and E119.

- Four ask who owns or approves a document, or how documents are classified. That information sits in short document-control tables, which rank below body text.
- In six of the seven, a correct passage was ranked 11 to 15.
- Every needed fact reached the top 10 in 7 of 21 questions that need several facts.

## Limits

- The policies and questions are synthetic.
- The scores cover the Python pipeline, not the Cloudflare demo.
- They measure retrieval, not the correctness of generated answers.
- About half of the questions reuse the policies' own wording and are easier: 0.77 MRR, against 0.62 for naturally worded questions.

## Running new retrieval

`scripts/evaluate_benchmark120.py` runs live retrieval with saved checkpoints. It makes no API calls unless `--max-new` and `--confirm-live` are given, and the held-out questions also need `--unlock-test`. Do not tune the system on held-out results.
