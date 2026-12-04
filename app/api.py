# The web service. Run with: uvicorn app.api:app --port 8000
import json
import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field


from contextlib import asynccontextmanager

from app.generate import METHOD, _search, answer, answer_stream


@asynccontextmanager
async def lifespan(app):
    _search(METHOD)("warm up", 1)  # load the models before the first user question
    yield


app = FastAPI(title="RAG Knowledge Assistant", lifespan=lifespan)

log = logging.getLogger("rag-api")


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    try:
        return answer(body.question)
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
                payload = json.dumps({"type": kind, "data": value}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
        except Exception:
            log.exception("stream failed")
            error = {"type": "error", "data": "The answer service failed. Try again later."}
            yield f"data: {json.dumps(error)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")