import pytest
from app.chunking import chunk_text


def test_chunking_returns_chunks_for_long_text():
    text = "This is a sentence about retrieval augmented generation. " * 200
    chunks = chunk_text(text, chunk_size=100, overlap=10)
    assert len(chunks) > 1
    assert all(chunk["text"] for chunk in chunks)
    assert chunks[0]["token_start"] == 0
    assert chunks[1]["token_start"] == chunks[0]["token_end"] - 10


def test_chunking_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)
