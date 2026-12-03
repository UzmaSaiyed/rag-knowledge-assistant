# Saves the text of each PDF into data/text/, with a marker before every page
from pathlib import Path

import pymupdf as fitz

out_dir = Path("data/text")
out_dir.mkdir(parents=True, exist_ok=True)

for pdf in sorted(Path("data/pdfs").glob("*.pdf")):
    doc = fitz.open(str(pdf))
    parts = []
    for page_no, page in enumerate(doc, 1):
        parts.append(f"\n===== {pdf.stem} | PAGE {page_no} =====\n")
        parts.append(page.get_text())
    (out_dir / f"{pdf.stem}.txt").write_text("".join(parts), encoding="utf-8")
    print(f"saved data/text/{pdf.stem}.txt ({len(doc)} pages)")