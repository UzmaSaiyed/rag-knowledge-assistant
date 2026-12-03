# Scores a search method on the labeled questions
# Run with: python -m app.evaluate --method hybrid --split dev
import argparse
import json
import re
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


def squash(text):
    # Keep lowercase letters and digits only, so spaces, hyphens and line breaks do not matter
    return re.sub(r"[^a-z0-9]", "", text.lower())


def first_rank(hits, test):
    # Position (starting at 1) of the first hit that passes the test, or None
    for position, hit in enumerate(hits, start=1):
        if test(hit):
            return position
    return None


def recall(results, key, k):
    return round(sum(1 for r in results if r[key] and r[key] <= k) / len(results), 3)


def mrr(results, key):
    return round(sum(1 / r[key] for r in results if r[key]) / len(results), 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="vector", choices=list(METHODS))
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--final", action="store_true", help="needed to use the test split")
    parser.add_argument("--name", default=None, help="name for the saved result file")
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

        # Page hit: a chunk from the right paper and page (lenient)
        page_rank = first_rank(
            hits, lambda h: h["doc_id"] == q["doc_id"] and h["page"] == q["page"]
        )
        # Evidence hit: a chunk from the right paper that contains the evidence quote (strict)
        evidence = squash(q["evidence"])
        evidence_rank = first_rank(
            hits, lambda h: h["doc_id"] == q["doc_id"] and evidence in squash(h["text"])
        )

        results.append(
            {
                "id": q["id"],
                "question": q["question"],
                "gold": f"{q['doc_id']} p{q['page']}",
                "page_rank": page_rank,
                "evidence_rank": evidence_rank,
                "ms": round(ms, 1),
                "top3": [f"{h['doc_id']} p{h['page']}" for h in hits[:3]],
            }
        )

    n = len(results)
    metrics = {
        "page_recall@5": recall(results, "page_rank", 5),
        "page_recall@10": recall(results, "page_rank", 10),
        "page_mrr@10": mrr(results, "page_rank"),
        "evidence_recall@5": recall(results, "evidence_rank", 5),
        "evidence_recall@10": recall(results, "evidence_rank", 10),
        "evidence_mrr@10": mrr(results, "evidence_rank"),
        "avg_ms": round(sum(r["ms"] for r in results) / n, 1),
    }

    print(f"Method: {args.method} | split: {args.split} | answerable questions: {n}")
    for name, value in metrics.items():
        print(f"  {name}: {value}")

    print("\nQuestions whose evidence is not in the top 5 chunks:")
    for r in results:
        if not r["evidence_rank"] or r["evidence_rank"] > 5:
            print(f"  {r['id']} gold {r['gold']} | evidence rank {r['evidence_rank']}")
            print(f"      {r['question']}")

    # Save everything, so every number in the README comes from a file
    out = {
        "method": args.name or args.method,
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
    path = Path("results") / f"retrieval_{args.name or args.method}_{args.split}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()