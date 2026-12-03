# Usage: python scripts/show_page.py paper01 4
import sys
from pathlib import Path

import pymupdf as fitz

doc_id = sys.argv[1]
page = int(sys.argv[2])  # first page is 1

doc = fitz.open(Path("data/pdfs") / f"{doc_id}.pdf")
print(f"--- {doc_id} | page {page} of {len(doc)} ---")
print(doc[page - 1].get_text())