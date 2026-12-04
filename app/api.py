# The web service. Run with: uvicorn app.api:app --port 8000
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import MAX_UPLOAD_MB
from app.db import connect, ensure_feedback_table
from app.generate import METHOD, _search, answer, answer_stream
from app.upload import UploadError, add_document, delete_document, list_documents

log = logging.getLogger("rag-api")


@asynccontextmanager
async def lifespan(app):
    _search(METHOD)("warm up", 1)  # load the models before the first user question
    conn = connect()
    ensure_feedback_table(conn)
    conn.close()
    yield


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Feedback(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(min_length=1, max_length=5000)
    helpful: bool
    chunk_ids: list[int] = []


def public(result):
    # The passages sent to Gemini are only needed by the evaluation scripts
    return {k: v for k, v in result.items() if k != "contexts"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    try:
        return public(answer(body.question))
    except Exception:
        log.exception("answer failed")
        return JSONResponse(
            status_code=503, content={"error": "The answer service failed. Try again later."}
        )


@app.post("/ask/stream")
def ask_stream(body: Ask):
    # Server-sent events: many "token" events, then one "done" event with the citations
    def events():
        try:
            for kind, value in answer_stream(body.question):
                if kind == "done":
                    value = public(value)
                payload = json.dumps({"type": kind, "data": value}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception:
            log.exception("stream failed")
            error = {"type": "error", "data": "The answer service failed. Try again later."}
            yield f"data: {json.dumps(error)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/documents")
def documents():
    return list_documents()


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    # Read at most the limit plus one byte, so a huge file is not loaded into memory
    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    try:
        return add_document(file.filename or "", data)
    except UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        log.exception("upload failed")
        raise HTTPException(status_code=500, detail="The upload failed. Try again later.")


@app.delete("/documents/{doc_id}")
def delete(doc_id: str):
    try:
        return {"deleted_chunks": delete_document(doc_id)}
    except UploadError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/feedback")
def feedback(body: Feedback):
    conn = connect()
    try:
        ensure_feedback_table(conn)
        conn.execute(
            "INSERT INTO feedback (question, answer, helpful, chunk_ids) VALUES (%s, %s, %s, %s)",
            (body.question, body.answer, body.helpful, body.chunk_ids),
        )
    finally:
        conn.close()
    return {"status": "saved"}


@app.get("/feedback/summary")
def feedback_summary():
    conn = connect()
    try:
        ensure_feedback_table(conn)
        up, down = conn.execute(
            "SELECT count(*) FILTER (WHERE helpful), count(*) FILTER (WHERE NOT helpful) FROM feedback"
        ).fetchone()
    finally:
        conn.close()
    return {"thumbs_up": up, "thumbs_down": down}
