# Reads every PDF, splits each page into chunks, embeds them, stores them in pgvector
# Run with: python -m app.ingest
# The functions here are also used when a user uploads a PDF or Markdown file.
import csv
import re
import time

import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, MANIFEST, PDF_DIR
from app.db import connect, create_indexes, create_table

LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
MIN_CHUNK_CHARS = 40  # skip tiny pieces such as page numbers


def clean_page(text):
    # Remove null characters. Postgres cannot store them.
    text = text.replace("\x00", "")
    # Join words that were split with a hyphen at the end of a line.
    # Known small flaw: a real hyphen at a line end (multi-document) loses its hyphen.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    for old, new in LIGATURES.items():
        text = text.replace(old, new)
    # Keep paragraph breaks, turn single line breaks into spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_markdown(text):
    # A Markdown file has no pages, so each section (starting at a "#" or "##" heading)
    # plays the role of a page. Section numbers start at 1.
    text = text.replace("\x00", "")
    sections, current = [], []
    for line in text.splitlines():
        if re.match(r"#{1,2}\s", line) and "".join(current).strip():
            sections.append("\n".join(current))
            current = []
        current.append(line)
    if "".join(current).strip():
        sections.append("\n".join(current))
    return [re.sub(r"[ \t]+", " ", s).strip() for s in sections]


def pdf_pages(source):
    # source is a file path or the raw bytes of a PDF. Returns the cleaned text of every page.
    if isinstance(source, (bytes, bytearray)):
        pdf = fitz.open(stream=bytes(source), filetype="pdf")
    else:
        pdf = fitz.open(source)
    with pdf:
        return [clean_page(page.get_text()) for page in pdf]


def make_chunks(doc_id, title, pages):
    # pages: list of texts. Page numbers start at 1. A chunk never crosses a page.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    records = []  # (doc_id, title, page, chunk_index, text)
    pages_read = 0
    for page_number, text in enumerate(pages, start=1):
        if not text:
            continue
        pages_read += 1
        index = 0
        for piece in splitter.split_text(text):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            records.append((doc_id, title, page_number, index, piece))
            index += 1
    return records, pages_read


def main():
    start = time.time()

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        titles = {r["doc_id"].strip(): r["title"].strip() for r in csv.DictReader(f)}

    # Step 1: read pages and cut them into chunks. Each chunk keeps its page number.
    records = []
    pages_read = 0
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        doc_id = pdf_path.stem
        doc_records, doc_pages = make_chunks(
            doc_id, titles.get(doc_id, doc_id), pdf_pages(pdf_path)
        )
        records += doc_records
        pages_read += doc_pages
    print(f"Read {pages_read} pages, made {len(records)} chunks (chunk size {CHUNK_SIZE})")

    # Step 2: turn every chunk into a vector
    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()
    vectors = model.encode(
        [r[4] for r in records],
        batch_size=32,
        normalize_embeddings=True,  # unit length, so cosine distance works well
        show_progress_bar=True,
    )

    # Step 3: store everything in Postgres, all rows together or none at all
    conn = connect()
    rows = [r + (vec,) for r, vec in zip(records, vectors)]
    with conn.transaction():
        create_table(conn, dim)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_id, title, page, chunk_index, text, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                rows,
            )
    create_indexes(conn)
    conn.close()

    print(f"Stored {len(rows)} chunks ({dim} dimensions) in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
