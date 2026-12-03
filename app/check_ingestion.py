# Checks the stored chunks: counts, page numbers, and that every question's source page exists
# Run with: python -m app.check_ingestion
import json

import pymupdf as fitz

from app.config import PDF_DIR, QUESTIONS
from app.db import connect

conn = connect()
problems = []

total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
dim = conn.execute("SELECT vector_dims(embedding) FROM chunks LIMIT 1").fetchone()[0]
print(f"Total chunks: {total} | embedding size: {dim}")

# Page counts of the real PDFs
pdf_pages = {}
for p in PDF_DIR.glob("*.pdf"):
    with fitz.open(p) as pdf:
        pdf_pages[p.stem] = len(pdf)

rows = conn.execute(
    "SELECT doc_id, COUNT(*), COUNT(DISTINCT page), MIN(page), MAX(page) "
    "FROM chunks GROUP BY doc_id ORDER BY doc_id"
).fetchall()

print(f"{'doc':<8}{'chunks':>8}{'pages':>8}{'PDF pages':>11}{'min':>5}{'max':>5}")
for doc_id, n_chunks, n_pages, min_p, max_p in rows:
    print(f"{doc_id:<8}{n_chunks:>8}{n_pages:>8}{pdf_pages.get(doc_id, 0):>11}{min_p:>5}{max_p:>5}")
    if min_p < 1 or max_p > pdf_pages.get(doc_id, 0):
        problems.append(f"{doc_id}: page number outside the PDF")

missing = set(pdf_pages) - {r[0] for r in rows}
if missing:
    problems.append(f"no chunks for: {sorted(missing)}")

empty = conn.execute("SELECT COUNT(*) FROM chunks WHERE length(trim(text)) < 40").fetchone()[0]
if empty:
    problems.append(f"{empty} chunks are almost empty")

avg_len = conn.execute("SELECT AVG(length(text)) FROM chunks").fetchone()[0]
print(f"Average chunk length: {avg_len:.0f} characters")

# Every answerable question must have at least one chunk on its source page
checked = 0
for line in open(QUESTIONS, encoding="utf-8"):
    q = json.loads(line)
    if not q["answerable"]:
        continue
    checked += 1
    found = conn.execute(
        "SELECT 1 FROM chunks WHERE doc_id = %s AND page = %s LIMIT 1",
        (q["doc_id"], q["page"]),
    ).fetchone()
    if not found:
        problems.append(f"{q['id']}: no chunk on {q['doc_id']} page {q['page']}")
print(f"Source pages checked for {checked} answerable questions")

# One sample chunk, to look at with your own eyes
sample = conn.execute(
    "SELECT doc_id, page, chunk_index, text FROM chunks WHERE doc_id = 'paper01' AND page = 5 "
    "ORDER BY chunk_index LIMIT 1"
).fetchone()
if sample:
    print(f"\nSample: {sample[0]} page {sample[1]} chunk {sample[2]}")
    print(sample[3][:300])

if problems:
    print("\nProblems found:")
    for p in problems:
        print(" -", p)
else:
    print("\nAll checks passed.")