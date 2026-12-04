# Checks the judge is not saying "true" to everything.
# Real answers are paired with unrelated sources, so the judge should say "not faithful".
# Run with: python -m scripts.judge_check
import json
import time

from google import genai

from app.db import connect
from app.eval_answers import PAUSE, judge, with_retry

with open("results/answers_hybrid_rerank_k8_repeat_dev.json", encoding="utf-8") as f:
    data = json.load(f)
answered = [r for r in data["questions"] if r["gold_answerable"] and r["answered"]][:10]

conn = connect()
client = genai.Client()
said_faithful = 0
for r in answered:
    doc_id = r["citations"][0]["doc_id"]
    row = conn.execute(
        "SELECT doc_id, page, text FROM chunks WHERE doc_id <> %s ORDER BY random() LIMIT 1",
        (doc_id,),
    ).fetchone()
    fake = {
        "answer": r["answer"],
        "citations": [{"n": 1, "doc_id": row[0], "page": row[1], "text": row[2]}],
    }
    verdict = with_retry(lambda: judge(client, r["question"], fake))
    said_faithful += bool(verdict["faithful"])
    print(f"{r['id']}: judge said faithful={verdict['faithful']} | {verdict['judge_reason']}")
    time.sleep(PAUSE)

print(f"\nJudge called {said_faithful} of {len(answered)} mismatched answers faithful (should be 0)")