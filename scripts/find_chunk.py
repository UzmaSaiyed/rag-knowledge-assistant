# Finds chunks that contain a word, and shows where the search ranks them
# Run with: python -m scripts.find_chunk "question" paper05 "15%"
import sys

from app.db import connect
from app.retrieval import build_hybrid_search

question, doc_id, word = sys.argv[1], sys.argv[2], sys.argv[3]
conn = connect()
rows = conn.execute(
    "SELECT id, page, chunk_index, text FROM chunks "
    "WHERE doc_id = %s AND text ILIKE %s ORDER BY id",
    (doc_id, f"%{word}%"),
).fetchall()
print(f"{len(rows)} chunk(s) in {doc_id} contain '{word}'")

ranked = [c["id"] for c in build_hybrid_search()(question, 50)]
for chunk_id, page, index, text in rows:
    rank = ranked.index(chunk_id) + 1 if chunk_id in ranked else "not in top 50"
    pos = text.lower().find(word.lower())
    print(f"page {page}, chunk {index}, search rank: {rank}")
    print("    ..." + text[max(0, pos - 100) : pos + 150].replace("\n", " ") + "...")