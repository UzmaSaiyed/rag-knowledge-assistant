# Scores the whole pipeline on the labeled questions and logs the run to MLflow
# Run with: python -m app.eval_answers --name hybrid_rerank_k8 --method hybrid_rerank --k 8 --split dev
import argparse
import json
import os
import time
from pathlib import Path

import mlflow
from google import genai
from google.genai import errors, types

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, QUESTIONS, RERANK_MODEL
from app.evaluate import squash
from app.generate import BUILDERS, MODEL, _search, answer_stream

JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)
PAUSE = float(os.getenv("PAUSE", "5"))  # seconds between Gemini calls, for the free-tier limit

JUDGE_SYSTEM = (
    "You check an answer against the sources it cites. Reply as JSON with these keys: "
    "faithful (true only if every claim in the answer is supported by the cited sources), "
    "relevant (true only if the answer addresses the question that was asked), "
    "reason (one short sentence)."
)


def with_retry(fn):
    # The free tier sometimes refuses calls for a moment, so wait and try again
    for attempt in range(1, 5):
        try:
            return fn()
        except errors.APIError as e:
            if attempt == 4:
                raise
            wait = 20 * attempt
            print(f"    Gemini error ({e.code}), waiting {wait}s and trying again")
            time.sleep(wait)


def ask(question, method, k):
    start = time.time()
    first = None
    result = None
    for kind, value in answer_stream(question, k=k, method=method):
        if kind == "token" and first is None:
            first = time.time()
        if kind == "done":
            result = value
    end = time.time()
    return result, ((first or end) - start) * 1000, (end - start) * 1000


def judge(client, question, result):
    sources = "\n\n".join(
        f"[{c['n']}] ({c['doc_id']}, page {c['page']})\n{c['text']}" for c in result["citations"]
    )
    response = client.models.generate_content(
        model=JUDGE_MODEL,
        contents=f"Question: {question}\n\nAnswer: {result['answer']}\n\nCited sources:\n\n{sources}",
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM,
            response_mime_type="application/json",
            temperature=0,
        ),
    )
    try:
        data = json.loads(response.text)
        return {
            "faithful": bool(data.get("faithful")),
            "relevant": bool(data.get("relevant")),
            "judge_reason": str(data.get("reason", ""))[:200],
        }
    except (json.JSONDecodeError, TypeError, AttributeError):
        return {"faithful": None, "relevant": None, "judge_reason": "judge reply was not valid JSON"}


def rate(values):
    return round(sum(values) / len(values), 3) if values else None


def average(values):
    return round(sum(values) / len(values), 1) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--method", default="hybrid_rerank", choices=list(BUILDERS))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--final", action="store_true", help="needed to use the test split")
    args = parser.parse_args()

    if args.split == "test" and not args.final:
        raise SystemExit("The test split is sealed. Add --final only for the final run.")

    with open(QUESTIONS, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in questions if q["split"] == args.split]

    client = genai.Client()
    _search(args.method)("warm up", 1)  # load the models first, so it is not timed

    rows = []
    for i, q in enumerate(questions, start=1):
        result, ttft, total = with_retry(lambda: ask(q["question"], args.method, args.k))
        time.sleep(PAUSE)
        row = {
            "id": q["id"],
            "question": q["question"],
            "gold_answerable": q["answerable"],
            "answered": result["answerable"],
            "answer": result["answer"],
            "citations": [
                {"n": c["n"], "doc_id": c["doc_id"], "page": c["page"]} for c in result["citations"]
            ],
            # Passages Gemini was given; scripts/eval_ragas.py and grade_answers.py read these
            "contexts": result["contexts"],
            "cited_text": [c["text"] for c in result["citations"]],
            "citation_correct": None,
            "faithful": None,
            "relevant": None,
            "judge_reason": None,
            "ttft_ms": round(ttft, 1),
            "total_ms": round(total, 1),
            "search_ms": result["search_ms"],
        }
        if q["answerable"] and result["answerable"]:
            evidence = squash(q["evidence"])
            row["citation_correct"] = any(
                c["doc_id"] == q["doc_id"] and evidence in squash(c["text"])
                for c in result["citations"]
            )
            row.update(with_retry(lambda: judge(client, q["question"], result)))
            time.sleep(PAUSE)
        rows.append(row)
        print(f"[{i}/{len(questions)}] {q['id']} answered={row['answered']} gold={q['answerable']}")

    answerable = [r for r in rows if r["gold_answerable"]]
    unanswerable = [r for r in rows if not r["gold_answerable"]]
    answered = [r for r in answerable if r["answered"]]
    judged = [r for r in answered if r["faithful"] is not None]
    metrics = {
        "answerable_questions": len(answerable),
        "answered_rate_on_answerable": rate([r["answered"] for r in answerable]),
        "unanswerable_questions": len(unanswerable),
        "correct_refusal_rate": rate([not r["answered"] for r in unanswerable]),
        "citation_correct_rate": rate([r["citation_correct"] for r in answered]),
        "faithfulness_rate": rate([r["faithful"] for r in judged]),
        "relevancy_rate": rate([r["relevant"] for r in judged]),
        "avg_ttft_ms": average([r["ttft_ms"] for r in rows]),
        "avg_search_ms": average([r["search_ms"] for r in rows]),
        "avg_total_ms": average([r["total_ms"] for r in rows]),
    }
    print(f"\nRun: {args.name} | split: {args.split} | judged answers: {len(judged)}")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    settings = {
        "name": args.name,
        "split": args.split,
        "search_method": args.method,
        "k": args.k,
        "gemini_model": MODEL,
        "judge_model": JUDGE_MODEL,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL if "rerank" in args.method else "none",
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }
    out = {"settings": settings, "metrics": metrics, "questions": rows}
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / f"answers_{args.name}_{args.split}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("rag-knowledge-assistant")
    with mlflow.start_run(run_name=f"{args.name}_{args.split}"):
        mlflow.log_params(settings)
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()