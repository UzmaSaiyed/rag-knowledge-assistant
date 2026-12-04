# Adds one uploaded PDF or Markdown file to the running knowledge base
import re
import threading

from app.config import MAX_UPLOAD_MB, UPLOAD_PREFIX
from app.db import connect, ensure_table
from app.ingest import make_chunks, pdf_pages, split_markdown
from app.retrieval import _model, reset_index

_lock = threading.Lock()  # one upload at a time, because the search index is rebuilt


class UploadError(ValueError):
    pass


def _doc_id(filename, kind):
    stem = re.sub(r"\.[^.]+$", "", filename)
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:40] or "file"
    return f"{UPLOAD_PREFIX}{'md_' if kind == 'md' else ''}{slug}"


def add_document(filename, data):
    name = filename.lower()
    if name.endswith(".pdf"):
        kind = "pdf"
    elif name.endswith((".md", ".markdown")):
        kind = "md"
    else:
        raise UploadError("Only .pdf and .md files are supported.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    if not data:
        raise UploadError("The file is empty.")

    try:
        if kind == "pdf":
            if not data.startswith(b"%PDF"):
                raise UploadError("This does not look like a PDF file.")
            pages = pdf_pages(data)
        else:
            pages = split_markdown(data.decode("utf-8", errors="replace"))
    except UploadError:
        raise
    except Exception as e:
        raise UploadError(f"Could not read the file ({type(e).__name__}).") from e

    doc_id = _doc_id(filename, kind)
    title = re.sub(r"\.[^.]+$", "", filename)
    records, units = make_chunks(doc_id, title, pages)
    if not records:
        raise UploadError(
            "No text found in the file. Scanned PDFs (pictures of pages) are not supported."
        )

    with _lock:
        vectors = _model().encode(
            [r[4] for r in records], batch_size=32, normalize_embeddings=True
        )
        conn = connect()
        try:
            ensure_table(conn, len(vectors[0]))
            with conn.transaction():
                # Uploading the same file name again replaces the old version
                conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO chunks (doc_id, title, page, chunk_index, text, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s)",
                        [r + (v,) for r, v in zip(records, vectors)],
                    )
        finally:
            conn.close()
        reset_index()

    return {
        "doc_id": doc_id,
        "title": title,
        "kind": kind,
        "pages_or_sections": units,
        "chunks": len(records),
    }


def delete_document(doc_id):
    # Only uploaded files can be removed, never the 21 papers
    if not doc_id.startswith(UPLOAD_PREFIX):
        raise UploadError("Only uploaded files can be deleted.")
    with _lock:
        conn = connect()
        try:
            count = conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,)).rowcount
        finally:
            conn.close()
        reset_index()
    return count


def list_documents():
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT doc_id, title, count(*) FROM chunks GROUP BY doc_id, title ORDER BY doc_id"
        ).fetchall()
    except Exception:
        rows = []  # the table does not exist yet
    finally:
        conn.close()
    return [
        {
            "doc_id": r[0],
            "title": r[1],
            "chunks": r[2],
            "uploaded": r[0].startswith(UPLOAD_PREFIX),
        }
        for r in rows
    ]
