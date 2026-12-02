
import pytest

from src.chunking import chunk_text, chunk_documents


def test_empty_text():
    assert chunk_text("") == []


def test_short_text():
    text = "Hello world"
    assert chunk_text(text, 1000, 200) == [text]


def test_exact_chunk_size():
    text = "A" * 1000
    chunks = chunk_text(text, 1000, 200)

    assert len(chunks) == 1
    assert len(chunks[0]) == 1000


def test_multiple_chunks():
    text = "A" * 2500
    chunks = chunk_text(text, 1000, 200)

    assert len(chunks) == 3
    assert [len(chunk) for chunk in chunks] == [1000, 1000, 900]


def test_overlap():
    text = "A" * 2500
    chunks = chunk_text(text, 1000, 200)

    assert chunks[0][800:] == chunks[1][:200]
    assert chunks[1][800:] == chunks[2][:200]


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("Hello", 100, 100)

    with pytest.raises(ValueError):
        chunk_text("Hello", 100, -1)


def test_document_metadata():
    documents = [
        {
            "source": "machine_learning.txt",
            "content": "A" * 2500,
        },
        {
            "source": "python_basics.txt",
            "content": "B" * 500,
        },
    ]

    chunks = chunk_documents(documents, 1000, 200)

    assert len(chunks) == 4

    assert chunks[0]["document_id"] == "machine_learning"
    assert chunks[0]["source_name"] == "machine_learning.txt"
    assert chunks[0]["chunk_id"] == 0

    assert chunks[1]["chunk_id"] == 1

    assert chunks[3]["document_id"] == "python_basics"
    assert chunks[3]["chunk_id"] == 0
