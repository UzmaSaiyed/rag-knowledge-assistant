# Scores a search method on the labeled questions
# Run with: python -m app.evaluate --method hybrid --split dev
import argparse
import json
import time
from pathlib import Path

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, QUESTIONS, RERANK_MODEL, RERANK_POOL
from app.retrieval import (
    CANDIDATES,
    QUERY_PREFIX,
    RRF_K,
    build_bm25_search,
    build_hybrid_rerank_search,
    build_hybrid_search,
    build_vector_rerank_search,
    build_vector_search,
)


METHODS = {
    "vector": build_vector_search,
    "bm25": build_bm25_search,
    "hybrid": build_hybrid_search,
    "vector_rerank": build_vector_rerank_search,
    "hybrid_rerank": build_hybrid_rerank_search,
}

K = 10  # how many chunks each search returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="vector", choices=list(METHODS))
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--final", action="store_true", help="needed to use the test split")
    args = parser.parse_args()

    # The test questions are only for the final numbers
    if args.split == "test" and not args.final:
        raise SystemExit("The test split is sealed. Add --final only for the final run.")

    with open(QUESTIONS, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    # Retrieval is scored on answerable questions only
    questions = [q for q in questions if q["split"] == args.split and q["answerable"]]

    search = METHODS[args.method]()
    search("warm up", 1)  # the first call is slow, so it is not timed

    results = []
    for q in questions:
        start = time.time()
        hits = search(q["question"], K)
        ms = (time.time() - start) * 1000

        # Rank of the first chunk that is on the right paper and page
        rank = None
        for position, hit in enumerate(hits, start=1):
            if hit["doc_id"] == q["doc_id"] and hit["page"] == q["page"]:
                rank = position
                break

        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "gold": f"{q['doc_id']} p{q['page']}",
                "rank": rank,
                "ms": round(ms, 1),
                "top3": [f"{h['doc_id']} p{h['page']}" for h in hits[:3]],
            }
        )

    n = len(results)
    metrics = {
        "recall@5": round(sum(1 for r in results if r["rank"] and r["rank"] <= 5) / n, 3),
        "recall@10": round(sum(1 for r in results if r["rank"]) / n, 3),
        "mrr@10": round(sum(1 / r["rank"] for r in results if r["rank"]) / n, 3),
        "avg_ms": round(sum(r["ms"] for r in results) / n, 1),
    }

    print(f"Method: {args.method} | split: {args.split} | answerable questions: {n}")
    for name, value in metrics.items():
        print(f"  {name}: {value}")

    print("\nQuestions not found in the top 5:")
    for r in results:
        if not r["rank"] or r["rank"] > 5:
            print(f"  {r['id']} gold {r['gold']} | rank {r['rank']} | top3 {r['top3']}")
            print(f"      {r['question']}")

    # Save everything, so every number in the README comes from a file
    out = {
        "method": args.method,
        "split": args.split,
        "settings": {
            "embed_model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "k": K,
            "query_prefix": QUERY_PREFIX,
            "candidates": CANDIDATES,
            "rrf_k": RRF_K,
            "rerank_model": RERANK_MODEL,
            "rerank_pool": RERANK_POOL,
        },
        "metrics": metrics,
        "questions": results,
    }
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"retrieval_{args.method}_{args.split}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()