# Puts the saved results of all methods in one table
# Run with: python -m app.compare
import json
import sys
from pathlib import Path

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
order = ["vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank", "hybrid_rerank_minilm"]

lines = [
    "| Method | re-ranker | page recall@5 | evidence recall@5 | evidence recall@10 | evidence MRR@10 | avg ms per question |",
    "|---|---|---|---|---|---|---|",
]
for name in order:
    path = Path("results") / f"retrieval_{name}_{split}.json"
    if not path.exists():
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    m = data["metrics"]
    model = data["settings"]["rerank_model"].split("/")[-1] if "rerank" in name else "-"
    lines.append(
        f"| {name} | {model} | {m['page_recall@5']} | {m['evidence_recall@5']} | "
        f"{m['evidence_recall@10']} | {m['evidence_mrr@10']} | {m['avg_ms']} |"
    )

text = "\n".join(lines)
print(text)
out = Path("results") / f"retrieval_comparison_{split}.md"
out.write_text(text + "\n", encoding="utf-8")
print(f"\nSaved {out}")