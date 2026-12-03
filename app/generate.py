# Answers a question from the retrieved chunks, with citations
# Run with: python -m app.generate "your question"
import json
import os
import sys

from google import genai
from google.genai import types

from app.retrieval import build_hybrid_rerank_search

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "8"))
NO_ANSWER = "I don't know based on the documents I have."

SYSTEM = (
    "You answer questions using only the numbered sources you are given. "
    "Put the number of the source after each sentence it supports, like [1] or [2]. "
    "If the sources do not contain the answer, set answerable to false and do not guess. "
    "Reply as JSON with these keys: answerable (true or false), "
    "answer (text), sources_used (list of source numbers)."
)

_shared = {}


def build_prompt(question, chunks):
    sources = "\n\n".join(
        f"[{i}] ({c['doc_id']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def answer(question, k=TOP_K):
    if "search" not in _shared:
        _shared["search"] = build_hybrid_rerank_search()
        _shared["client"] = genai.Client()  # reads GEMINI_API_KEY from the shell

    chunks = _shared["search"](question, k)
    response = _shared["client"].models.generate_content(
        model=MODEL,
        contents=build_prompt(question, chunks),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM,
            response_mime_type="application/json",
            temperature=0,
        ),
    )

    try:
        data = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        data = {"answerable": False, "answer": "", "sources_used": []}

    # Keep only source numbers that really exist
    used = set()
    for n in data.get("sources_used", []) or []:
        try:
            n = int(n)  # accepts 1 and "1"
        except (TypeError, ValueError):
            continue
        if 1 <= n <= len(chunks):
            used.add(n)
    used = sorted(used)
    answerable = bool(data.get("answerable")) and bool(data.get("answer")) and bool(used)

    return {
        "question": question,
        "answerable": answerable,
        "answer": data["answer"] if answerable else NO_ANSWER,
        "citations": [
            {"n": n, "doc_id": chunks[n - 1]["doc_id"], "page": chunks[n - 1]["page"]}
            for n in used
        ]
        if answerable
        else [],
        "retrieved": [f"{c['doc_id']} p{c['page']}" for c in chunks],
        "raw_reply": response.text,
    }


if __name__ == "__main__":
    result = answer(" ".join(sys.argv[1:]))
    print(json.dumps(result, indent=2, ensure_ascii=False))