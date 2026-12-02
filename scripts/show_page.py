# Usage: python scripts/show_page.py paper01 4
import sys
from pathlib import Path

from pypdf import PdfReader

doc_id = sys.argv[1]
page = int(sys.argv[2])  # first page is 1

reader = PdfReader(str(Path("data/pdfs") / f"{doc_id}.pdf"))
print(f"--- {doc_id} | page {page} of {len(reader.pages)} ---")
print(reader.pages[page - 1].extract_text())