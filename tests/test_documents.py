from io import BytesIO

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app import main
from app.main import app, extract_upload


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        ("notes.txt", b"Plain text"),
        ("notes.md", b"# Markdown"),
        ("notes.csv", b"name,value"),
        ("notes.json", b'{"name":"value"}'),
    ],
)
def test_extracts_text_formats(filename, content):
    assert extract_upload(filename, content) == content.decode("utf-8")


def test_extracts_docx():
    buffer = BytesIO()
    document = Document()
    document.add_paragraph("DOCX content")
    document.save(buffer)

    assert extract_upload("notes.docx", buffer.getvalue()) == "DOCX content"


def test_extracts_pdf_text(monkeypatch):
    class Page:
        def extract_text(self):
            return "PDF content"

    class Reader:
        pages = [Page()]

    monkeypatch.setattr(main, "PdfReader", lambda _: Reader())
    assert extract_upload("notes.pdf", b"pdf bytes") == "PDF content"


def test_rejects_unsupported_and_invalid_utf8_files():
    with pytest.raises(ValueError, match="Supported file types"):
        extract_upload("notes.exe", b"data")
    with pytest.raises(UnicodeDecodeError):
        extract_upload("notes.txt", b"\xff")


def test_upload_endpoint_passes_extracted_text_to_service(monkeypatch):
    received = {}

    class Service:
        def ingest(self, text, title, source):
            received.update(text=text, title=title, source=source)
            return {"chunks_indexed": 1, "tokens_estimated": 2}

    monkeypatch.setattr(main, "get_service", lambda: Service())
    response = TestClient(app).post(
        "/api/documents",
        data={"title": "Notes"},
        files={"file": ("notes.txt", b"Uploaded content", "text/plain")},
    )

    assert response.status_code == 200
    assert received == {
        "text": "Uploaded content",
        "title": "Notes",
        "source": "notes.txt",
    }


def test_query_rejects_whitespace_only_question():
    response = TestClient(app).post("/api/query", json={"question": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Question must not be empty."
