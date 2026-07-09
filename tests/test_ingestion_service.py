from groundedsearch.repositories.chunk_repository import InMemoryChunkRepository
from groundedsearch.repositories.document_repository import InMemoryDocumentRepository
from groundedsearch.services.chunking_service import ChunkingService
from groundedsearch.services.ingestion_service import IngestionService


def make_service():
    document_repository = InMemoryDocumentRepository()
    chunk_repository = InMemoryChunkRepository()
    chunking_service = ChunkingService(chunk_size_words=5, chunk_overlap_words=1)
    ingestion_service = IngestionService(document_repository, chunk_repository, chunking_service)
    return ingestion_service, document_repository, chunk_repository


def test_ingest_stores_document_and_chunks():
    ingestion_service, document_repository, chunk_repository = make_service()

    document, chunks = ingestion_service.ingest(
        title="Sample",
        text="the quick brown fox jumps over the lazy dog today",
        metadata={"source": "unit-test"},
    )

    assert document_repository.get(document.id) == document
    assert document.metadata == {"source": "unit-test"}
    assert chunk_repository.get_by_document(document.id) == chunks
    assert len(chunks) > 1
    assert all(chunk.document_id == document.id for chunk in chunks)


def test_ingest_multiple_documents_are_isolated():
    ingestion_service, document_repository, chunk_repository = make_service()

    doc_a, chunks_a = ingestion_service.ingest(title="A", text="alpha beta gamma delta epsilon zeta")
    doc_b, chunks_b = ingestion_service.ingest(title="B", text="one two three four five six seven")

    assert chunk_repository.get_by_document(doc_a.id) == chunks_a
    assert chunk_repository.get_by_document(doc_b.id) == chunks_b
    assert len(document_repository.list_all()) == 2
    assert len(chunk_repository.list_all()) == len(chunks_a) + len(chunks_b)
