from abc import ABC, abstractmethod

from groundedsearch.models.chunk import Chunk


class ChunkRepository(ABC):
    """Storage abstraction for chunks, kept separate from DocumentRepository
    since chunks are what the retrieval layer will eventually index and query."""

    @abstractmethod
    def add_many(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def get_by_document(self, document_id: str) -> list[Chunk]: ...

    @abstractmethod
    def list_all(self) -> list[Chunk]: ...


class InMemoryChunkRepository(ChunkRepository):
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def add_many(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)

    def get_by_document(self, document_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.document_id == document_id]

    def list_all(self) -> list[Chunk]:
        return list(self._chunks)
