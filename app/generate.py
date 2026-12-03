# Answers a question from the retrieved chunks, with citations
# Run with: python -m app.generate "your question"
import json
import os
import re
import sys

from google import genai
from google.genai import types

from app.retrieval import build_hybrid_rerank_search

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
TOP_K = int(os.getenv("TOP_K", "8"))
NO_ANSWER = "I don't know based on the documents I have."

SYSTEM = (
    "You answer questions using only the numbered sources you are given. "
    "After each sentence, put the number of the source that supports it, like [1] or [2]. "
    f"If the sources do not contain the answer, reply with exactly this sentence: {NO_ANSWER} "
    "Do not guess and do not use outside knowledge. Keep the answer short."
)

_shared = {}


def _search():
    if "search" not in _shared:
        _shared["search"] = build_hybrid_rerank_search()
    return _shared["search"]


def _client():
    if "client" not in _shared:
        _shared["client"] = genai.Client()  # reads GEMINI_API_KEY from the shell
    return _shared["client"]


def build_prompt(question, chunks):
    sources = "\n\n".join(
        f"[{i}] ({c['doc_id']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_numbers(text, count):
    # Reads markers like [3] or [1, 2] and keeps only numbers that are real sources
    found = set()
    for group in re.findall(r"\[([\d,\s]+)\]", text):
        for part in group.split(","):
            part = part.strip()
            if part.isdigit() and 1 <= int(part) <= count:
                found.add(int(part))
    return sorted(found)


def finish(question, chunks, text):
    text = text.strip()
    numbers = cited_numbers(text, len(chunks))
    refused = text.lower().replace("\u2019", "'").startswith("i don't know")
    # An answer that cites no source is not trusted
    answerable = bool(text) and not refused and bool(numbers)
    return {
        "question": question,
        "answerable": answerable,
        "answer": text if answerable else NO_ANSWER,
        "citations": [
            {"n": n, "doc_id": chunks[n - 1]["doc_id"], "page": chunks[n - 1]["page"]}
            for n in numbers
        ]
        if answerable
        else [],
        "retrieved": [f"{c['doc_id']} p{c['page']}" for c in chunks],
        "raw_reply": text,
    }


def answer_stream(question, k=TOP_K):
    # Yields ("token", text) pieces as Gemini writes, then ("done", result)
    chunks = _search()(question, k)
    stream = _client().models.generate_content_stream(
        model=MODEL,
        contents=build_prompt(question, chunks),
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
    )
    parts = []
    for piece in stream:
        if piece.text:
            parts.append(piece.text)
            yield "token", piece.text
    yield "done", finish(question, chunks, "".join(parts))


def answer(question, k=TOP_K):
    # Same as the stream, but waits and returns only the final result
    result = None
    for kind, value in answer_stream(question, k):
        if kind == "done":
            result = value
    return result


if __name__ == "__main__":
    print(json.dumps(answer(" ".join(sys.argv[1:])), indent=2, ensure_ascii=False))