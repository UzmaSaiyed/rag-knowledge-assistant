# Downloads all PDFs listed in data/manifest.csv
import csv
import time
from pathlib import Path

import requests
from pypdf import PdfReader

MANIFEST = Path("data/manifest.csv")
PDF_DIR = Path("data/pdfs")
PDF_DIR.mkdir(parents=True, exist_ok=True)

with open(MANIFEST, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

total_pages = 0
ok_count = 0

for row in rows:
    doc_id = row["doc_id"].strip()
    out_path = PDF_DIR / f"{doc_id}.pdf"

    # Download only if we do not already have the file
    if not out_path.exists():
        try:
            headers = {"User-Agent": "Mozilla/5.0 (student project)"}
            resp = requests.get(row["url"].strip(), headers=headers, timeout=60)
            resp.raise_for_status()
            # A real PDF starts with %PDF. Otherwise it is an error page.
            if not resp.content.startswith(b"%PDF"):
                print(f"[FAIL] {doc_id}: this link is not a PDF")
                continue
            out_path.write_bytes(resp.content)
        except Exception as e:
            print(f"[FAIL] {doc_id}: {e}")
            continue
        time.sleep(3)  # wait a little, be polite to the server

    # Count pages to make sure the file opens correctly
    try:
        pages = len(PdfReader(str(out_path)).pages)
    except Exception as e:
        print(f"[FAIL] {doc_id}: cannot read PDF ({e})")
        continue

    total_pages += pages
    ok_count += 1
    print(f"[OK] {doc_id:<10} {pages:>4} pages   {row['license']}")

print(f"\n{ok_count}/{len(rows)} PDFs ready, {total_pages} pages in total")