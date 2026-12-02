# Checks data/questions.jsonl for mistakes
import json
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

PDF_DIR = Path("data/pdfs")
QUESTIONS = Path("data/questions.jsonl")

# Page count of every PDF
page_counts = {p.stem: len(PdfReader(str(p)).pages) for p in PDF_DIR.glob("*.pdf")}

errors = []
questions = []

lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
for line_no, line in enumerate(lines, 1):
    if not line.strip():
        continue
    try:
        q = json.loads(line)
    except json.JSONDecodeError as e:
        errors.append(f"line {line_no}: bad JSON ({e})")
        continue

    questions.append(q)
    qid = q.get("id", f"line{line_no}")

    for key in ["id", "question", "answerable", "split"]:
        if key not in q:
            errors.append(f"{qid}: missing '{key}'")

    if q.get("split") not in ("dev", "test"):
        errors.append(f"{qid}: split must be 'dev' or 'test'")

    if q.get("answerable"):
        if q.get("doc_id") not in page_counts:
            errors.append(f"{qid}: doc_id '{q.get('doc_id')}' not found in data/pdfs")
        elif not (1 <= (q.get("page") or 0) <= page_counts[q["doc_id"]]):
            errors.append(f"{qid}: page {q.get('page')} is outside the PDF")
        if not q.get("evidence"):
            errors.append(f"{qid}: answerable question needs 'evidence'")
    else:
        if q.get("doc_id") or q.get("page"):
            errors.append(f"{qid}: unanswerable question must have null doc_id and page")

# Duplicate ids
for qid, count in Counter(q.get("id") for q in questions).items():
    if count > 1:
        errors.append(f"duplicate id: {qid}")

split = Counter(q.get("split") for q in questions)
unans = Counter((q.get("split"), not q.get("answerable")) for q in questions)
print(f"PDFs: {len(page_counts)} | questions: {len(questions)}")
print(f"dev: {split['dev']} (unanswerable {unans[('dev', True)]}) | "
      f"test: {split['test']} (unanswerable {unans[('test', True)]})")

if len(questions) != 50:
    errors.append(f"expected 50 questions, found {len(questions)}")
if not 20 <= len(page_counts) <= 40:
    errors.append(f"expected 20-40 PDFs, found {len(page_counts)}")

if errors:
    print("\nProblems found:")
    for e in errors:
        print(" -", e)
else:
    print("\nAll checks passed.")