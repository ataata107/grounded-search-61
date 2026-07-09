import pytest

from groundedsearch.models.document import Document
from groundedsearch.services.chunking_service import ChunkingService


def make_document(word_count: int) -> Document:
    text = " ".join(f"word{i}" for i in range(word_count))
    return Document(title="t", text=text)


def test_chunk_document_covers_all_words_with_overlap():
    service = ChunkingService(chunk_size_words=10, chunk_overlap_words=3)
    document = make_document(25)

    chunks = service.chunk_document(document)

    assert len(chunks) == 4
    assert chunks[0].start_word == 0
    assert chunks[0].end_word == 10
    assert chunks[1].start_word == 7
    assert chunks[1].end_word == 17
    assert chunks[-1].end_word == 25
    for i, chunk in enumerate(chunks):
        assert chunk.position == i
        assert chunk.document_id == document.id


def test_chunk_document_single_chunk_when_shorter_than_size():
    service = ChunkingService(chunk_size_words=50, chunk_overlap_words=5)
    document = make_document(10)

    chunks = service.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].text == document.text


def test_chunk_document_empty_text_returns_no_chunks():
    service = ChunkingService(chunk_size_words=10, chunk_overlap_words=2)
    document = Document(title="empty", text="")

    assert service.chunk_document(document) == []


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        ChunkingService(chunk_size_words=10, chunk_overlap_words=10)

    with pytest.raises(ValueError):
        ChunkingService(chunk_size_words=10, chunk_overlap_words=-1)


def test_invalid_chunk_size_rejected():
    with pytest.raises(ValueError):
        ChunkingService(chunk_size_words=0, chunk_overlap_words=0)
