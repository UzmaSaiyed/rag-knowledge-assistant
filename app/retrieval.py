# Search functions. Each one takes a question and returns the best chunks.
from sentence_transformers import SentenceTransformer

from app.config import EMBED_MODEL
from app.db import connect

# BGE works better for short questions when this sentence is put in front
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_vector_search():
    # Vector-only search: nearest chunks by cosine distance in pgvector
    model = SentenceTransformer(EMBED_MODEL)
    conn = connect()

    def search(question, k=10):
        vec = model.encode(QUERY_PREFIX + question, normalize_embeddings=True)
        rows = conn.execute(
            "SELECT doc_id, page, chunk_index, text, 1 - (embedding <=> %s) AS score "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (vec, vec, k),
        ).fetchall()
        return [
            {
                "doc_id": r[0],
                "page": r[1],
                "chunk_index": r[2],
                "text": r[3],
                "score": float(r[4]),
            }
            for r in rows
        ]

    return search