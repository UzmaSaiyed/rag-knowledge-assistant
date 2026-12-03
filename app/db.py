# Database helpers
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL


def connect():
    # Connect, make sure pgvector is on, and let psycopg handle vectors
    conn = psycopg.connect(DATABASE_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def create_table(conn, dim):
    # Start from an empty table each time, so re-running never makes duplicates
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            id SERIAL PRIMARY KEY,
            doc_id TEXT NOT NULL,
            title TEXT NOT NULL,
            page INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL,
            embedding vector({dim}) NOT NULL
        )
        """
    )


def create_indexes(conn):
    # Fast nearest-neighbour search (cosine distance) and fast page lookups
    conn.execute(
        "CREATE INDEX chunks_embedding_idx ON chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )
    conn.execute("CREATE INDEX chunks_doc_page_idx ON chunks (doc_id, page)")