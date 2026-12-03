# Converts data/questions_draft.csv into data/questions.jsonl
# Also warns if an evidence phrase is not on the stated page
import csv
import json
import re
from pathlib import Path

import pymupdf as fitz

CSV_PATH = Path("data/questions_draft.csv")
OUT_PATH = Path("data/questions.jsonl")
PDF_DIR = Path("data/pdfs")


def clean(text):
    # Turn all spaces and line breaks into single spaces
    return re.sub(r"\s+", " ", text).strip()


page_cache = {}


def page_text(doc_id, page):
    # Read the text of one PDF page (first page = 1), keep it for later
    key = (doc_id, page)
    if key not in page_cache:
        with fitz.open(PDF_DIR / f"{doc_id}.pdf") as doc:
            page_cache[key] = clean(doc[page - 1].get_text())
    return page_cache[key]


with open(CSV_PATH, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

warnings = 0
lines = []
for number, row in enumerate(rows, 1):
    answerable = row["answerable"].strip().lower() == "true"
    item = {
        "id": f"q{number:03d}",
        "question": row["question"].strip(),
        "answerable": answerable,
        "doc_id": row["doc_id"].strip() if answerable else None,
        "page": int(row["page"]) if answerable else None,
        "evidence": row["evidence"].strip() if answerable else "",
        "split": row["split"].strip(),
    }
    # Check that the evidence phrase really is on that page
    if answerable:
        try:
            found = clean(item["evidence"]) in page_text(item["doc_id"], item["page"])
        except Exception as e:
            print(f"WARNING {item['id']}: cannot read page ({e})")
            found = True
            warnings += 1
        if not found:
            print(f"WARNING {item['id']}: evidence not found on {item['doc_id']} page {item['page']}")
            warnings += 1
    lines.append(json.dumps(item, ensure_ascii=False))

OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} questions to {OUT_PATH}")
print(f"Warnings: {warnings}")