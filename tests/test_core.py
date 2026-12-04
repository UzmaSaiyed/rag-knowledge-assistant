# Fast tests that need no database, no models and no API key. Run with: pytest
import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.evaluate import squash
from app.generate import cited_numbers, finish
from app.ingest import clean_page, make_chunks, pdf_pages, split_markdown
from app.retrieval import fuse, tokenize
from app.upload import UploadError, add_document


def make_pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_clean_page_joins_hyphens_and_ligatures():
    assert clean_page("retrie-\nval of ﬁles\x00") == "retrieval of files"


def test_clean_page_keeps_paragraph_breaks():
    assert clean_page("one\ntwo\n\nthree") == "one two\n\nthree"


def test_chunks_never_cross_pages_and_pages_start_at_one():
    long_page = "word " * 600
    records, pages_read = make_chunks("d", "Doc", ["First page text " * 5, "", long_page])
    assert pages_read == 2
    assert {r[2] for r in records} == {1, 3}  # the empty page 2 is skipped
    assert all(len(r[4]) <= 1000 for r in records)
    assert [r[3] for r in records if r[2] == 3] == list(range(len([r for r in records if r[2] == 3])))


def test_split_markdown_makes_one_section_per_heading():
    text = "# Title\nintro text here\n\n## Part one\nbody one\n\n## Part two\nbody two\n"
    sections = split_markdown(text)
    assert len(sections) == 3
    assert sections[1].startswith("## Part one")


def test_pdf_pages_reads_bytes():
    pages = pdf_pages(make_pdf(["alpha beta", "gamma delta"]))
    assert pages == ["alpha beta", "gamma delta"]


def test_squash_ignores_spaces_hyphens_and_case():
    assert squash("Batch-size of 128") == squash("batch size  of\n128")


def test_tokenize_drops_stopwords():
    assert tokenize("What is the batch size?") == ["batch", "size"]


def test_fuse_prefers_chunks_found_by_both_searches():
    a = [{"id": 1}, {"id": 2}, {"id": 3}]
    b = [{"id": 3}, {"id": 1}, {"id": 4}]
    assert [c["id"] for c in fuse([a, b], 2)] == [1, 3]


def test_cited_numbers_keeps_only_real_sources():
    assert cited_numbers("A [1]. B [2, 9]. C [x]", 3) == [1, 2]


def chunk(i, doc="paper01"):
    return {"id": i, "doc_id": doc, "page": 1, "text": f"text {i}"}


def test_answer_without_a_citation_becomes_a_refusal():
    result = finish("q?", [chunk(1)], "The answer is 42.")
    assert result["answerable"] is False
    assert result["citations"] == []


def test_answer_with_citation_is_kept_and_marks_markdown_sections():
    chunks = [chunk(7, "upload_md_notes")]
    chunks[0]["page"] = 2
    from app import generate

    generate._shared["titles"] = {"upload_md_notes": "notes"}
    result = finish("q?", chunks, "It is so [1].")
    assert result["answerable"] is True
    assert result["citations"][0]["unit"] == "section"
    assert result["citations"][0]["chunk_id"] == 7


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("notes.txt", b"hello", "Only .pdf and .md"),
        ("empty.pdf", b"", "empty"),
        ("fake.pdf", b"not a pdf at all", "does not look like a PDF"),
    ],
)
def test_upload_rejects_bad_files(name, data, message):
    with pytest.raises(UploadError, match=message):
        add_document(name, data)


def test_upload_rejects_pdf_without_text():
    doc = pymupdf.open()
    doc.new_page()
    with pytest.raises(UploadError, match="No text found"):
        add_document("blank.pdf", doc.tobytes())


def test_api_upload_returns_400_for_unsupported_type():
    from app.api import app

    client = TestClient(app)  # no "with": the start-up step that needs the database is skipped
    r = client.post("/upload", files={"file": ("a.txt", b"hello")})
    assert r.status_code == 400
    assert "Only .pdf and .md" in r.json()["detail"]


def test_api_rejects_short_question_and_empty_feedback():
    from app.api import app

    client = TestClient(app)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/feedback", json={"question": "", "answer": "x", "helpful": True}).status_code == 422
