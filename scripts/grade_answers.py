# Lets you mark each answer right or wrong by hand, so the project has a measured answer accuracy.
# Run with: python -m scripts.grade_answers --name final_hybrid_rerank_k8 --split test
# For every answered question it shows the answer and the cited passages. Type:
#   y = correct, p = partly correct, n = wrong, q = stop and save what you have
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True)
parser.add_argument("--split", default="dev", choices=["dev", "test"])
args = parser.parse_args()

source = Path("results") / f"answers_{args.name}_{args.split}.json"
out_path = Path("results") / f"grading_{args.name}_{args.split}.json"
rows = json.loads(source.read_text(encoding="utf-8"))["questions"]
todo = [r for r in rows if r["gold_answerable"] and r["answered"] and "cited_text" in r]
if not todo:
    raise SystemExit("No answers with passage text. Run app.eval_answers again first.")

# Keep earlier grades, so you can stop and continue later
grades = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

for r in todo:
    if r["id"] in grades:
        continue
    print("\n" + "=" * 70)
    print(f"{r['id']}: {r['question']}\n\nANSWER:\n{r['answer']}\n")
    for c, text in zip(r["citations"], r["cited_text"]):
        print(f"--- [{c['n']}] {c['doc_id']} page {c['page']}\n{text}\n")
    while True:
        choice = input("Correct? (y / p / n / q) ").strip().lower()
        if choice in ("y", "p", "n", "q"):
            break
    if choice == "q":
        break
    grades[r["id"]] = {"y": "correct", "p": "partly", "n": "wrong"}[choice]
    out_path.write_text(json.dumps(grades, indent=2), encoding="utf-8")

done = list(grades.values())
print(f"\nGraded {len(done)} of {len(todo)} answers")
for label in ("correct", "partly", "wrong"):
    print(f"  {label}: {done.count(label)}")
if done:
    print(f"  answer accuracy (correct only): {done.count('correct') / len(done):.3f}")
