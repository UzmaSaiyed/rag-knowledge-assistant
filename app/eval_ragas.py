# Scores saved answers with the RAGAS library (faithfulness and answer relevancy)
# Run with: python -m app.eval_ragas --name hybrid_rerank_k8 --split dev
# It reads results/answers_<name>_<split>.json, which must have been made by app.eval_answers
# after the "contexts" field was added. Needs GEMINI_API_KEY and ragas (requirements-dev.txt).
import argparse
import json
import math
import os
import warnings
from pathlib import Path

import mlflow
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy
from ragas.run_config import RunConfig

from app.config import EMBED_MODEL
from app.generate import MODEL

warnings.filterwarnings("ignore", category=DeprecationWarning)

JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)
WORKERS = int(os.getenv("RAGAS_WORKERS", "2"))  # keep low for the Gemini free tier


def mean(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return round(sum(values) / len(values), 3) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="name used with eval_answers")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    args = parser.parse_args()

    source = Path("results") / f"answers_{args.name}_{args.split}.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    # Only answers that were given and that should be answered (refusals have nothing to check)
    rows = [r for r in data["questions"] if r["gold_answerable"] and r["answered"]]
    if rows and "contexts" not in rows[0]:
        raise SystemExit(
            "This answers file has no passage text. Run app.eval_answers again, then this script."
        )

    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
            }
            for r in rows
        ]
    )
    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=JUDGE_MODEL, temperature=0, api_key=os.environ["GEMINI_API_KEY"]
        )
    )
    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=EMBED_MODEL))

    result = evaluate(
        dataset=dataset,
        # strictness=1: Gemini models accept only one generation per call (the default of 3 fails)
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1)],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=WORKERS, timeout=180, max_retries=8),
        show_progress=True,
    )
    frame = result.to_pandas()

    per_question = []
    for r, (_, scores) in zip(rows, frame.iterrows()):
        per_question.append(
            {
                "id": r["id"],
                "faithfulness": None if math.isnan(scores["faithfulness"]) else round(float(scores["faithfulness"]), 3),
                "answer_relevancy": None if math.isnan(scores["answer_relevancy"]) else round(float(scores["answer_relevancy"]), 3),
            }
        )
    metrics = {
        "answers_scored": len(rows),
        "ragas_faithfulness": mean([q["faithfulness"] for q in per_question]),
        "ragas_answer_relevancy": mean([q["answer_relevancy"] for q in per_question]),
        "faithfulness_scored": sum(1 for q in per_question if q["faithfulness"] is not None),
        "answer_relevancy_scored": sum(1 for q in per_question if q["answer_relevancy"] is not None),
    }
    print(f"\nRAGAS on {args.name} ({args.split})")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    print("\nLowest faithfulness:")
    scored = [q for q in per_question if q["faithfulness"] is not None]
    for q in sorted(scored, key=lambda q: q["faithfulness"])[:5]:
        print(f"  {q['id']}: {q['faithfulness']}")

    out = {
        "settings": {
            "answers_file": source.name,
            "ragas_judge_model": JUDGE_MODEL,
            "ragas_embedding_model": EMBED_MODEL,
            **data["settings"],
        },
        "metrics": metrics,
        "questions": per_question,
    }
    path = Path("results") / f"ragas_{args.name}_{args.split}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {path}")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("rag-knowledge-assistant")
    with mlflow.start_run(run_name=f"ragas_{args.name}_{args.split}"):
        mlflow.log_params({"answers_file": source.name, "judge_model": JUDGE_MODEL})
        mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
        mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()