# Adds one question at a time to data/questions.jsonl and checks your label
import json
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader
import pymupdf as fitz

PDF_DIR = Path("data/pdfs")
QUESTIONS = Path("data/questions.jsonl")
page_cache = {}


def clean(text):
    # Lowercase and remove extra spaces/new lines so matching is easier
    return re.sub(r"\s+", " ", text).lower()

def page_text(doc_id, page):
    if doc_id not in page_cache:
        page_cache[doc_id] = fitz.open(str(PDF_DIR / f"{doc_id}.pdf"))
    return page_cache[doc_id][page - 1].get_text()

def load_questions():
    if not QUESTIONS.exists():
        return []
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def show_counts(questions):
    c = Counter((q["split"], not q["answerable"]) for q in questions)
    print("\n--- Progress ---")
    print(f"Total: {len(questions)}/50")
    print(f"dev : {c[('dev', False)] + c[('dev', True)]}/30  (unanswerable {c[('dev', True)]}/6)")
    print(f"test: {c[('test', False)] + c[('test', True)]}/20  (unanswerable {c[('test', True)]}/4)")


def ask_yes_no(prompt):
    while True:
        answer = input(prompt + " (y/n): ").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"


while True:
    questions = load_questions()
    show_counts(questions)

    question = input("\nQuestion (press Enter to stop): ").strip()
    if not question:
        break

    answerable = ask_yes_no("Can the PDFs answer it?")
    doc_id, page, evidence = None, None, ""

    if answerable:
        doc_id = input("doc_id (for example paper07): ").strip()
        pdf_path = PDF_DIR / f"{doc_id}.pdf"
        if not pdf_path.exists():
            print("That doc_id does not exist. Question not saved.")
            continue
        total_pages = len(PdfReader(str(pdf_path)).pages)
        try:
            page = int(input(f"PDF page number (1 to {total_pages}): "))
        except ValueError:
            print("Page must be a number. Question not saved.")
            continue
        if not 1 <= page <= total_pages:
            print("Page is outside the PDF. Question not saved.")
            continue
        evidence = input("Evidence (a short phrase copied from that page): ").strip()

        # Check that the phrase really appears on that page
        if clean(evidence) not in clean(page_text(doc_id, page)):
            print("WARNING: this phrase was not found on that page.")
            if not ask_yes_no("Save anyway?"):
                continue

    while True:
        split = input("Split, d = dev, t = test: ").strip().lower()
        if split in ("d", "t"):
            break
    split = "dev" if split == "d" else "test"

    numbers = [int(q["id"][1:]) for q in questions] or [0]
    new_q = {
        "id": f"q{max(numbers) + 1:03d}",
        "question": question,
        "answerable": answerable,
        "doc_id": doc_id,
        "page": page,
        "evidence": evidence,
        "split": split,
    }
    with open(QUESTIONS, "a", encoding="utf-8") as f:
        f.write(json.dumps(new_q, ensure_ascii=False) + "\n")
    print(f"Saved {new_q['id']}")

print("\nDone. Now run: python scripts/validate_questions.py")