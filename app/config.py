# Settings shared by all scripts
import os
from pathlib import Path

# Same values as docker-compose.yml (local development only)
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://rag:rag_local@localhost:5432/rag"
)

# Embedding model. Can be changed with the EMBED_MODEL environment variable.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_POOL = 30  # how many chunks the re-ranker looks at
PDF_DIR = Path("data/pdfs")
MANIFEST = Path("data/manifest.csv")
QUESTIONS = Path("data/questions.jsonl")

# Chunk size is counted in characters
# Both can be changed with environment variables (used by scripts/chunk_size_sweep.py)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Uploaded files
MAX_UPLOAD_MB = 20
UPLOAD_PREFIX = "upload_"