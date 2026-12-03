# Puts the saved results of all methods in one table
# Run with: python -m app.compare
import json
import sys
from pathlib import Path

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
order = ["vector", "bm25", "hybrid", "vector_rerank", "hybrid_rerank"]

lines = [
    "| Method | recall@5 | recall@10 | MRR@10 | avg ms per question |",
    "|---|---|---|---|---|",
]
for name in order:
    path = Path("results") / f"retrieval_{name}_{split}.json"
    if not path.exists():
        continue
    m = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    lines.append(
        f"| {name} | {m['recall@5']} | {m['recall@10']} | {m['mrr@10']} | {m['avg_ms']} |"
    )

text = "\n".join(lines)
print(text)
out = Path("results") / f"retrieval_comparison_{split}.md"
out.write_text(text + "\n", encoding="utf-8")
print(f"\nSaved {out}")