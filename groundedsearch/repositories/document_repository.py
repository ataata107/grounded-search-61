from abc import ABC, abstractmethod

from groundedsearch.models.document import Document


class DocumentRepository(ABC):
    """Storage abstraction for source documents, so callers do not depend on a
    specific persistence technology (in-memory today, a database later)."""

    @abstractmethod
    def add(self, document: Document) -> None: ...

    @abstractmethod
    def get(self, document_id: str) -> Document | None: ...

    @abstractmethod
    def list_all(self) -> list[Document]: ...


class InMemoryDocumentRepository(DocumentRepository):
    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}

    def add(self, document: Document) -> None:
        self._documents[document.id] = document

    def get(self, document_id: str) -> Document | None:
        return self._documents.get(document_id)

    def list_all(self) -> list[Document]:
        return list(self._documents.values())
