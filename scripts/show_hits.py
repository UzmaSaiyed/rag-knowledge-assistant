# Shows the chunks a search returns for a question, and whether they contain a word
# Run with: python -m scripts.show_hits "question" "word"
import sys

from app.retrieval import build_hybrid_search

question, word = sys.argv[1], sys.argv[2]
for i, c in enumerate(build_hybrid_search()(question, 5), start=1):
    found = word.lower() in c["text"].lower()
    print(f"[{i}] {c['doc_id']} p{c['page']} | contains '{word}': {found}")
    print("    " + c["text"][:300].replace("\n", " "))