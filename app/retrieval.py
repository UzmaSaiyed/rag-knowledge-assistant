# Search functions. Each one takes a question and returns the best chunks.
import re

from rank_bm25 import BM25Okapi

from app.config import EMBED_MODEL, RERANK_MODEL, RERANK_POOL

from app.db import connect

# BGE works better for short questions when this sentence is put in front
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 50  # how many chunks each search hands to the fusion
RRF_K = 60  # standard constant for reciprocal rank fusion

# Very common words that carry no meaning for keyword search
STOPWORDS = set(
    "a an and are as at be by for from how in is it of on or that the this to "
    "was were what when which who why with does did do can".split()
)

# Things loaded once and reused (database connection, models, BM25 index)
_shared = {}


def _conn():
    if "conn" not in _shared:
        _shared["conn"] = connect()
    return _shared["conn"]


def _model():
    if "model" not in _shared:
        from sentence_transformers import SentenceTransformer  # slow import, loaded when first needed

        _shared["model"] = SentenceTransformer(EMBED_MODEL)
    return _shared["model"]


def reset_index():
    # Called after an upload or delete: the keyword index is rebuilt on the next search
    _shared.pop("bm25", None)
    _shared.pop("chunks", None)
    try:
        from app import generate

        generate._shared.pop("titles", None)
    except ImportError:
        pass


def tokenize(text):
    # Lowercase words and numbers, without the stopwords
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def _bm25():
    # Read all chunks once and build the BM25 index in memory
    if "bm25" not in _shared:
        rows = _conn().execute(
            "SELECT id, doc_id, page, chunk_index, text FROM chunks ORDER BY id"
        ).fetchall()
        chunks = [
            {"id": r[0], "doc_id": r[1], "page": r[2], "chunk_index": r[3], "text": r[4]}
            for r in rows
        ]
        _shared["chunks"] = chunks
        _shared["bm25"] = BM25Okapi([tokenize(c["text"]) for c in chunks])
    return _shared["bm25"], _shared["chunks"]


def vector_candidates(question, k):
    # Nearest chunks by cosine distance in pgvector
    vec = _model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    rows = _conn().execute(
        "SELECT id, doc_id, page, chunk_index, text, 1 - (embedding <=> %s) AS score "
        "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
        (vec, vec, k),
    ).fetchall()
    return [
        {
            "id": r[0],
            "doc_id": r[1],
            "page": r[2],
            "chunk_index": r[3],
            "text": r[4],
            "score": float(r[5]),
        }
        for r in rows
    ]


def bm25_candidates(question, k):
    # Best chunks by keyword match
    index, chunks = _bm25()
    scores = index.get_scores(tokenize(question))
    best = scores.argsort()[::-1][:k]
    return [dict(chunks[i], score=float(scores[i])) for i in best]


def fuse(result_lists, k):
    # Reciprocal rank fusion: a chunk gets 1 / (RRF_K + rank) from every list it is in
    points = {}
    by_id = {}
    for results in result_lists:
        for rank, chunk in enumerate(results, start=1):
            points[chunk["id"]] = points.get(chunk["id"], 0) + 1 / (RRF_K + rank)
            by_id.setdefault(chunk["id"], chunk)
    order = sorted(points, key=points.get, reverse=True)[:k]
    return [dict(by_id[i], score=points[i]) for i in order]


def build_vector_search():
    return lambda question, k=10: vector_candidates(question, k)


def build_bm25_search():
    _bm25()  # build the index now, so it is not counted in the timing
    return lambda question, k=10: bm25_candidates(question, k)


def build_hybrid_search():
    _bm25()

    def search(question, k=10):
        return fuse(
            [
                vector_candidates(question, CANDIDATES),
                bm25_candidates(question, CANDIDATES),
            ],
            k,
        )

    return search

def _reranker():
    if "reranker" not in _shared:
        from sentence_transformers import CrossEncoder

        _shared["reranker"] = CrossEncoder(RERANK_MODEL, max_length=512)
    return _shared["reranker"]


def rerank(question, chunks, k):
    # The cross-encoder reads the question and each chunk together and scores them
    scores = _reranker().predict([(question, c["text"]) for c in chunks])
    best = scores.argsort()[::-1][:k]
    return [dict(chunks[i], score=float(scores[i])) for i in best]


def build_vector_rerank_search():
    _reranker()
    return lambda question, k=10: rerank(
        question, vector_candidates(question, RERANK_POOL), k
    )


def build_hybrid_rerank_search():
    hybrid = build_hybrid_search()
    _reranker()
    return lambda question, k=10: rerank(question, hybrid(question, RERANK_POOL), k)