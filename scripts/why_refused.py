# Shows why a question got "I don't know": was the evidence sent to Gemini, and what did it reply
# Run with: python -m scripts.why_refused q002 q006 q011 q014
import json
import sys
import time

from app.config import QUESTIONS
from app.evaluate import squash
from app.generate import METHOD, TOP_K, _search, answer

with open(QUESTIONS, encoding="utf-8") as f:
    questions = {q["id"]: q for q in (json.loads(line) for line in f if line.strip())}

for qid in sys.argv[1:]:
    q = questions[qid]
    chunks = _search(METHOD)(q["question"], TOP_K)
    evidence = squash(q["evidence"])
    rank = next(
        (
            i
            for i, c in enumerate(chunks, start=1)
            if c["doc_id"] == q["doc_id"] and evidence in squash(c["text"])
        ),
        None,
    )
    result = answer(q["question"])
    print(f"{qid}: {q['question']}")
    print(f"  evidence quote: {q['evidence']}")
    print(f"  evidence in the {TOP_K} chunks sent to Gemini: {'rank ' + str(rank) if rank else 'NO'}")
    print(f"  Gemini reply: {result['raw_reply'][:300]}")
    print()
    time.sleep(5)