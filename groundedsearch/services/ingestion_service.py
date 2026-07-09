from groundedsearch.models.chunk import Chunk
from groundedsearch.models.document import Document
from groundedsearch.repositories.chunk_repository import ChunkRepository
from groundedsearch.repositories.document_repository import DocumentRepository
from groundedsearch.services.chunking_service import ChunkingService


class IngestionService:
    """Orchestrates turning raw text into stored Documents + Chunks.

    Depends on repository and chunking abstractions rather than concrete
    storage, so the underlying persistence can change without touching
    ingestion logic.
    """

    def __init__(
        self,
        document_repository: DocumentRepository,
        chunk_repository: ChunkRepository,
        chunking_service: ChunkingService,
    ):
        self._document_repository = document_repository
        self._chunk_repository = chunk_repository
        self._chunking_service = chunking_service

    def ingest(self, title: str, text: str, metadata: dict | None = None) -> tuple[Document, list[Chunk]]:
        document = Document(title=title, text=text, metadata=metadata or {})
        self._document_repository.add(document)

        chunks = self._chunking_service.chunk_document(document)
        self._chunk_repository.add_many(chunks)

        return document, chunks
