# Shows each question with the text around its evidence, for a quick check
# Usage: python scripts/review_questions.py 1 10   (questions 1 to 10)
import json
import re
import sys
from pathlib import Path

import pymupdf as fitz


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


start = int(sys.argv[1]) if len(sys.argv) > 1 else 1
end = int(sys.argv[2]) if len(sys.argv) > 2 else 10

lines = Path("data/questions.jsonl").read_text(encoding="utf-8").splitlines()
for line in lines[start - 1:end]:
    q = json.loads(line)
    print("-" * 70)
    print(q["id"], q["split"], "|", q["question"])
    if not q["answerable"]:
        print("UNANSWERABLE: no paper should answer this")
        continue
    with fitz.open(Path("data/pdfs") / f"{q['doc_id']}.pdf") as doc:
        text = clean(doc[q["page"] - 1].get_text())
    i = text.find(clean(q["evidence"]))
    print(f"{q['doc_id']} page {q['page']}:")
    print("...", text[max(0, i - 200): i + len(q["evidence"]) + 250], "...")