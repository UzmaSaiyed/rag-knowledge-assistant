| Method | re-ranker | page recall@5 | evidence recall@5 | evidence recall@10 | evidence MRR@10 | avg ms per question |
|---|---|---|---|---|---|---|
| vector | - | 0.667 | 0.5 | 0.75 | 0.35 | 43.4 |
| bm25 | - | 0.75 | 0.625 | 0.833 | 0.365 | 5.4 |
| hybrid | - | 0.875 | 0.667 | 0.833 | 0.42 | 30.3 |
| vector_rerank | bge-reranker-base | 0.833 | 0.708 | 0.833 | 0.569 | 11268.7 |
| hybrid_rerank | bge-reranker-base | 0.875 | 0.75 | 0.875 | 0.552 | 9930.6 |
| hybrid_rerank_minilm | ms-marco-MiniLM-L-6-v2 | 0.917 | 0.792 | 0.875 | 0.556 | 2624.4 |
