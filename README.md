# RAG Knowledge Assistant

A question-answering app over 21 research papers, and over any PDF or Markdown file you upload. You ask a question, it finds the right passages, and Gemini answers using only those passages. Every answer cites the paper and page. If the documents do not contain the answer, it says "I don't know". You can rate each answer with a thumbs up or down.

It is built with Python, FastAPI, PostgreSQL with pgvector, BGE embeddings, BM25, a cross-encoder re-ranker, Gemini, MLflow, Streamlit and Docker Compose.

## Screenshots

Answer with its source passage:

![Answer with a citation](docs/chat-answer.png)

A question the papers cannot answer:

![I don't know](docs/chat-dont-know.png)

Running from a clean clone with `docker compose up`:

![Docker Compose](docs/docker-compose-chat.png)

The evaluation runs in MLflow:

![MLflow runs](docs/mlflow-runs.png)

## How it works

1. **Ingestion.** The PDFs are read page by page. Each page is cut into chunks of about 1000 characters (150 overlap). A chunk never crosses a page, so every chunk has exactly one page number. The chunks are embedded with `BAAI/bge-small-en-v1.5` and stored in pgvector.
2. **Search.** Two searches run for each question: vector search and BM25 keyword search. Their results are merged with Reciprocal Rank Fusion.
3. **Re-ranking.** A cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads the question together with each of the top 30 chunks and re-orders them. The best 8 go to Gemini.
4. **Answer.** Gemini (`gemini-3.5-flash-lite`) writes a short answer and puts a source number like `[6]` after each sentence. The code checks those numbers. An answer with no valid source is replaced by "I don't know".
5. **API and page.** FastAPI streams the answer word by word. Streamlit shows it, and each source opens to show the exact passage.
6. **Upload.** A PDF or Markdown file added in the sidebar is cut into chunks, embedded and searchable within seconds. For Markdown, each `#` or `##` section counts as a "page". Uploaded files can be removed again. The 21 papers cannot be removed.
7. **Feedback.** The thumbs up/down is stored in PostgreSQL with the question, the answer and the ids of the passages that were cited.

## Data

- 21 open-access papers from the ACL Anthology (licence CC BY 4.0). They are about retrieval, RAG and evaluation. 353 pages, 1671 chunks.
- 50 questions I wrote by hand, each with the paper, the page and a short evidence quote copied from the paper.
- 40 are answerable and 10 are not (the papers do not contain the answer).
- The questions are split into **dev** (30: 24 answerable, 6 not) and **test** (20: 16 answerable, 4 not). All choices were made on dev. The test split was run once at the end.

## How retrieval was measured

For each answerable question, a search method returns 10 chunks. Two checks:

- **Page hit:** a returned chunk is from the right paper and page. This is generous, because a page has several chunks.
- **Evidence hit:** a returned chunk from the right paper contains the evidence quote. This is the strict one, and the main one.

Metrics: recall@5 (the evidence is in the top 5), recall@10, and MRR@10 (how high the first correct chunk is).

I first scored only by page. That made search look better than it was: the BERT question counted as found, but the chunk with the answer was ranked 8th, and Gemini correctly said "I don't know". That is why the evidence check exists.

## Results

### Retrieval, dev set (24 answerable questions)

| Method | Re-ranker | Page recall@5 | Evidence recall@5 | Evidence recall@10 | Evidence MRR@10 | Time per question |
|---|---|---|---|---|---|---|
| vector | - | 0.667 | 0.500 | 0.750 | 0.350 | 0.04 s |
| BM25 | - | 0.750 | 0.625 | 0.833 | 0.365 | 0.005 s |
| hybrid | - | 0.875 | 0.667 | 0.833 | 0.420 | 0.03 s |
| vector + re-ranker | bge-reranker-base | 0.833 | 0.708 | 0.833 | 0.569 | 11.3 s |
| hybrid + re-ranker | bge-reranker-base | 0.875 | 0.750 | 0.875 | 0.552 | 9.9 s |
| **hybrid + re-ranker** | **MiniLM-L-6-v2** | 0.917 | **0.792** | 0.875 | 0.556 | 2.6 s |

Hybrid search beat vector alone and BM25 alone. The re-ranker added the most on MRR (0.42 to about 0.55). The small MiniLM re-ranker scored as well as the large one and was about 4 times faster, so it is the default. One question is worth about 4 points on dev, so small gaps between rows are noise.

### Chunk size, dev set (hybrid + MiniLM re-ranker, 24 answerable questions)

| Chunk size | Overlap | Evidence recall@5 | Evidence recall@10 | Evidence MRR@10 |
|---|---|---|---|---|
| 500 | 75 | 0.750 | 0.792 | 0.562 |
| **1000 (used)** | 150 | **0.792** | **0.875** | 0.556 |
| 1500 | 225 | 0.625 | 0.750 | 0.341 |

1500 is clearly worse. 500 and 1000 are within one question of each other, and 1000 is better at recall@10, so I kept 1000. Smaller chunks can also split an evidence quote in two, which the strict check counts as a miss.

### Retrieval, test set (16 answerable questions, run once)

| Method | Re-ranker | Page recall@5 | Evidence recall@5 | Evidence recall@10 | Evidence MRR@10 | Time per question |
|---|---|---|---|---|---|---|
| vector (baseline) | - | 0.562 | 0.625 | 0.625 | 0.393 | 0.08 s |
| **hybrid + re-ranker (final)** | MiniLM-L-6-v2 | 0.938 | **0.938** | 0.938 | 0.729 | 4.3 s |

The evidence for 15 of 16 questions is in the top 5, against 10 of 16 for vector alone. The test scores are higher than dev for the same setup. The test set has only 16 questions (one question is about 6 points), so I do not read it as an improvement, only as "the gain holds on questions not used for any decision".

### Full pipeline, dev set (30 questions)

Each row runs the whole app: search, Gemini answer, citation check, and an LLM judge. "Answered" is out of 24 answerable questions, "refused" is out of 6 unanswerable ones.

| Setup | Chunks sent | Answered | Refused correctly | Citation correct |
|---|---|---|---|---|
| vector | 5 | 20 / 24 | 6 / 6 | 0.45 (9 of 20) |
| hybrid | 5 | 17 / 24 | 6 / 6 | 0.647 (11 of 17) |
| hybrid + re-ranker | 5 | 19 / 24 | 6 / 6 | 0.737 (14 of 19) |
| hybrid + re-ranker | 8 | 20 / 24 | 6 / 6 | 0.90 (18 of 20) |
| same, run again | 8 | 20 / 24 | 6 / 6 | 0.85 (17 of 20) |
| same, third run (used for RAGAS below) | 8 | 21 / 24 | 6 / 6 | 0.857 (18 of 21) |

"Citation correct" means a cited chunk contains the evidence quote. Better retrieval gives better citations (0.45 to about 0.9), and sending 8 chunks beat sending 5. The two identical runs differ by one question, which shows how much a run changes by chance. This is why the final setup is hybrid + MiniLM re-ranking with 8 chunks.

### Final result, test set (20 questions)

The test split was run twice with the same setup. The second run was only needed to save the passage text for RAGAS and hand grading. The results are the same.

| Measure | Run 1 | Run 2 |
|---|---|---|
| Answered answerable questions | 15 of 16 | 15 of 16 |
| Said "I don't know" on unanswerable questions | 4 of 4 | 4 of 4 |
| Citation correct (a cited chunk has the evidence) | 13 of 15 (0.867) | 13 of 15 (0.867) |
| My Gemini judge: faithful / relevant | 15 of 15 / 15 of 15 | 15 of 15 / 15 of 15 |
| RAGAS faithfulness / answer relevancy | not run | 1.000 / 0.938 (15 answers) |
| Answers checked by hand | not done | 15 of 15 correct |
| Time to first word / total | 6.9 s / 7.0 s | 13.9 s / 21.9 s |

The one answerable question that was refused (q041) was refused in both runs. The time differs a lot between runs because Gemini was slower and returned 503 errors on the second day. Search and re-ranking took about 4 s in both.

### RAGAS on the dev answers (21 answers)

| Measure | Result |
|---|---|
| RAGAS faithfulness | 1.000 |
| RAGAS answer relevancy | 0.912 |

Faithfulness is 1.0 in every run, so changing the setup never "raised" it. What changed with better search is that the cited passages contained the evidence more often (see the citation column above).

All numbers come from the files in `results/`.

## Limits

- **Small question set.** 50 questions, 16 answerable in the final test. One question moves a score by 4 to 6 points.
- **I wrote the questions and the evidence quotes.** Some are easy to match by keywords, which helps BM25.
- **Answer correctness was checked by hand, by me, on 15 answers** (the test run). All 15 were correct. That is one grader and a small sample, and the questions have evidence quotes, not written gold answers.
- **The judges are Gemini grading Gemini** (my own check and RAGAS), and they can be too generous. Faithfulness was 1.0 in every run. I checked it with a test where it saw real answers paired with unrelated sources, and it rejected all 10. That shows it catches clear mismatches, not small errors such as a wrong number in a mostly right answer.
- **The page check is generous** (see above), so the evidence numbers are the ones to trust.
- **One evidence quote per question.** A question can have other valid passages that count as misses.
- **Text extraction is imperfect.** Tables come out as jumbled text. Line-break hyphens are joined, which can glue a real hyphenated word together.
- **Some answerable questions are still refused.** On dev, q002 and q006 are search misses, and q011 was refused although the evidence was among the 8 chunks, so the answer prompt is too strict there. Another question was refused in one run and answered in the next.
- **Speed.** The re-ranker runs on CPU, so search alone takes about 4 s, and the total ranged from 7 s to 22 s depending on Gemini. A GPU would make it much faster.
- **Gemini free tier.** It returns occasional 503 errors and has daily limits. The evaluation script waits and retries.
- **One user at a time.** There is no login and no conversation memory. The page only shows past messages. Anyone who can open the page can upload and remove files, so keep it on your own machine.
- **Uploads.** Up to 20 MB, `.pdf` and `.md` only. Scanned PDFs (pictures of pages) have no text and are rejected. Uploaded files are not part of the evaluation, and running `python -m app.ingest` again removes them.
- **Library versions are not pinned.** A future release of a library could change behaviour.

## Run it

You need Docker and a Gemini API key.

```powershell
git clone https://github.com/UzmaSaiyed/rag-knowledge-assistant.git
cd rag-knowledge-assistant
Copy-Item .env.example .env
```

Put your key in `.env` (`GEMINI_API_KEY=...`), then:

```powershell
docker compose up --build
```

The first start takes about 10 to 15 minutes. It builds the image, downloads the 21 PDFs and ingests them. Later starts take under a minute. Open `http://localhost:8501`.

The API is on `http://localhost:8000` (`/docs` lists the endpoints: `/health`, `/ask`, `/ask/stream`, `/upload`, `/documents`, `/feedback`).

## Develop without Docker

Needs Python 3.12 and Docker (for the database).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
docker compose up db -d
python -m scripts.download_pdfs
python -m app.ingest
$env:GEMINI_API_KEY = "your key"
uvicorn app.api:app --port 8000
streamlit run ui\streamlit_app.py
```

## Run the evaluation

Run these on the 21 papers only (no uploaded files), with the database from `python -m app.ingest`.

```powershell
python -m app.evaluate --method hybrid_rerank --split dev        # retrieval only
python -m app.compare                                            # table of all retrieval runs
python -m scripts.chunk_size_sweep                               # compare chunk sizes 500, 1000, 1500
python -m app.eval_answers --name hybrid_rerank_k8 --method hybrid_rerank --k 8 --split dev
python -m app.eval_ragas --name hybrid_rerank_k8 --split dev     # RAGAS scores for those answers
python -m scripts.grade_answers --name hybrid_rerank_k8 --split dev   # mark answers right or wrong by hand
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Methods: `vector`, `bm25`, `hybrid`, `vector_rerank`, `hybrid_rerank`. The test split needs `--final` and should be used once, at the end. Results are written to `results/`.

## Tests

```powershell
pytest
```

17 quick tests (no database, models or API key needed): text cleaning, chunking, Markdown sections, rank fusion, citation parsing, upload checks and API input checks. They run on every push through GitHub Actions.

## Project layout

```
app/        ingestion, upload, search, answer generation, API, evaluation (incl. RAGAS)
ui/         Streamlit chat page
scripts/    PDF download, chunk-size sweep, hand grading, question checks
tests/      pytest tests
data/       paper list (manifest.csv) and the 50 questions
results/    every saved score, as JSON and tables
docs/       screenshots
```

## Data licence

The papers are open access from the ACL Anthology under CC BY 4.0. The PDFs are downloaded when you first run the project and are not stored in this repository.