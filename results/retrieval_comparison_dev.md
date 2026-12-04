| Method | chunk size | re-ranker | page recall@5 | evidence recall@5 | evidence recall@10 | evidence MRR@10 | avg ms per question |
|---|---|---|---|---|---|---|---|
| vector | 1000 | - | 0.667 | 0.5 | 0.75 | 0.35 | 43.4 |
| bm25 | 1000 | - | 0.75 | 0.625 | 0.833 | 0.365 | 5.4 |
| hybrid | 1000 | - | 0.875 | 0.667 | 0.833 | 0.42 | 30.3 |
| vector_rerank | 1000 | bge-reranker-base | 0.833 | 0.708 | 0.833 | 0.569 | 11268.7 |
| hybrid_rerank | 1000 | bge-reranker-base | 0.875 | 0.75 | 0.875 | 0.552 | 9930.6 |
| hybrid_rerank_minilm | 1000 | ms-marco-MiniLM-L-6-v2 | 0.917 | 0.792 | 0.875 | 0.556 | 2624.4 |
| hybrid_rerank_c500 | 500 | ms-marco-MiniLM-L-6-v2 | 0.917 | 0.75 | 0.792 | 0.562 | 626.8 |
| hybrid_rerank_c1000 | 1000 | ms-marco-MiniLM-L-6-v2 | 0.917 | 0.792 | 0.875 | 0.556 | 1863.9 |
| hybrid_rerank_c1500 | 1500 | ms-marco-MiniLM-L-6-v2 | 0.792 | 0.625 | 0.75 | 0.341 | 1683.2 |
