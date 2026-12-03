# Checks that each question's evidence quote exists inside at least one chunk
# Run with: python -m scripts.check_evidence
import json
import re

from app.config import QUESTIONS
from app.db import connect


def squash(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


conn = connect()
chunks = {}
for doc_id, page, text in conn.execute("SELECT doc_id, page, text FROM chunks"):
    chunks.setdefault(doc_id, []).append((page, squash(text)))

with open(QUESTIONS, encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]

problems = 0
for q in questions:
    if not q["answerable"]:
        continue
    evidence = squash(q["evidence"])
    pages = sorted({p for p, t in chunks.get(q["doc_id"], []) if evidence in t})
    if not pages:
        problems += 1
        print(f"{q['id']} ({q['split']}) {q['doc_id']} p{q['page']}: NOT inside any single chunk")
    elif q["page"] not in pages:
        problems += 1
        print(f"{q['id']} ({q['split']}) gold p{q['page']} but the text is on pages {pages}")
print(f"\n{problems} question(s) with a problem")