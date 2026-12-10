# Policy wording assistant with clause citations

Answers questions about insurance policy wordings and regulatory circulars. Every answer cites the clause it came from, like `[P07-3.1]`. When the retrieved clauses do not hold the answer, the assistant says so instead of guessing.

## Pipeline

1. **Chunking** (`rag/chunking.py`). One chunk per clause, prefixed with the document title and section heading. A clause like "up to 2 per cent of the sum insured" means nothing without knowing whose policy it is.
2. **Hybrid retrieval** (`rag/retrievers.py`). BM25 and dense scores are fused with reciprocal rank fusion, and the top 20 clauses are kept. Dense retrieval uses a sentence-transformer when `EMBED_MODEL` is set. Otherwise it falls back to LSA (TF-IDF plus SVD), so the index builds offline.
3. **Reranking** (`rag/rerank.py`). A cross-encoder (`ms-marco-MiniLM-L-6-v2`) rescores the 20 clauses and keeps 5.
4. **Answering** (`rag/answer.py`). The model sees only those 5 clauses and must cite clause IDs. A citation to a clause it was not shown is dropped. An answer left with no valid citation becomes a refusal.
5. **API** (`rag/api.py`). `POST /ask` returns the answer, the citations and the retrieved clauses.

## Corpus

`corpus/build_corpus.py` writes 40 synthetic documents: 32 policy wordings from 8 fictional insurers across 4 products, and 8 regulatory circulars. The policies are near-duplicates on purpose. Every insurer has a waiting-period clause and a room-rent clause, with different numbers. The retriever has to find the right insurer, not only the right topic.

## Evaluation

`eval/questions.jsonl` has 120 questions. 90 are answerable and paraphrased away from the clause wording. 30 are unanswerable by design: they ask about cover that no policy has, or name insurers that sound like ones in the corpus but are not.

```bash
pip install -r requirements.txt
python corpus/build_corpus.py
python -m eval.run_eval --retrieval-only      # no API key needed
OPENAI_API_KEY=... python -m eval.run_eval    # adds answer accuracy and refusals
```

Retrieval hit@3 on the 90 answerable questions, LSA dense backend:

| Retriever | Hit@3 |
|---|---|
| BM25 | 83.3% |
| Dense (LSA) | 67.8% |
| Hybrid (RRF) | 85.6% |
| Hybrid + cross-encoder rerank | 100.0% |

Reranking costs about 180 ms per question on a laptop CPU. The 100% comes from a clean synthetic corpus. Expect lower numbers on scanned real policy PDFs, where chunking is the harder problem.

An answer counts as correct when it cites the gold clause and contains the gold number. A refusal counts as correct only on an unanswerable question.

## Run the API

```bash
OPENAI_API_KEY=... uvicorn rag.api:app --reload
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "What is the room rent cap in Dhruva Health Senior Citizen Health?"}'
```

## Tests

```bash
pytest -q
```
