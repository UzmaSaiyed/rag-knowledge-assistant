# Reads every PDF, splits each page into chunks, embeds them, stores them in pgvector
# Run with: python -m app.ingest
import csv
import re
import time

import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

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


def main():
    start = time.time()

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        titles = {r["doc_id"].strip(): r["title"].strip() for r in csv.DictReader(f)}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    # Step 1: read pages and cut them into chunks. Each chunk keeps its page number.
    records = []  # (doc_id, title, page, chunk_index, text)
    pages_read = 0
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        doc_id = pdf_path.stem
        with fitz.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):  # first page = 1
                text = clean_page(page.get_text())
                if not text:
                    continue
                pages_read += 1
                pieces = splitter.split_text(text)
                index = 0
                for piece in pieces:
                    if len(piece) < MIN_CHUNK_CHARS:
                        continue
                    records.append(
                        (doc_id, titles.get(doc_id, doc_id), page_number, index, piece)
                    )
                    index += 1
    print(f"Read {pages_read} pages, made {len(records)} chunks")

    # Step 2: turn every chunk into a vector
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