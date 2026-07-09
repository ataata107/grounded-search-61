from groundedsearch.clients.llm_client import AnthropicLLMClient, LLMClient
from groundedsearch.config.settings import settings
from groundedsearch.repositories.chunk_repository import ChunkRepository, InMemoryChunkRepository
from groundedsearch.repositories.document_repository import DocumentRepository, InMemoryDocumentRepository
from groundedsearch.services.chunking_service import ChunkingService
from groundedsearch.services.dense_retrieval_service import DenseRetrievalService
from groundedsearch.services.entity_extraction_service import EntityExtractionService
from groundedsearch.services.entity_resolution_service import (
    EntityResolutionService,
    GraphEntityResolutionService,
)
from groundedsearch.services.explanation_service import RetrievalExplanationService
from groundedsearch.services.grounded_generation_service import GroundedGenerationService
from groundedsearch.services.hybrid_retrieval_service import HybridRetrievalService
from groundedsearch.services.ingestion_service import IngestionService
from groundedsearch.services.retrieval_service import RetrievalService
from groundedsearch.services.sparse_retrieval_service import SparseRetrievalService


class Container:
    """Composition root: wires the in-memory repositories, retrieval,
    entity-resolution, and generation services into the objects the API
    layer calls.

    Kept separate from the FastAPI app object itself so the same wiring can
    be reused in tests (with a fake `LLMClient`) without going through HTTP,
    and so route handlers stay thin orchestration rather than owning
    business logic.
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.document_repository: DocumentRepository = InMemoryDocumentRepository()
        self.chunk_repository: ChunkRepository = InMemoryChunkRepository()

        self.chunking_service = ChunkingService(
            settings.chunk_size_words, settings.chunk_overlap_words
        )
        self.ingestion_service = IngestionService(
            self.document_repository, self.chunk_repository, self.chunking_service
        )

        self._retrieval_services: list[RetrievalService] = [
            SparseRetrievalService(),
            DenseRetrievalService(settings.dense_embedding_dim),
        ]
        self.hybrid_retrieval_service = HybridRetrievalService(
            self._retrieval_services, rrf_k=settings.rrf_k
        )

        self.entity_extraction_service = EntityExtractionService()
        self.entity_resolution_service: EntityResolutionService = GraphEntityResolutionService(
            settings.entity_similarity_threshold
        )

        self.llm_client: LLMClient = llm_client or AnthropicLLMClient()
        self.grounded_generation_service = GroundedGenerationService(self.llm_client)

        self.explanation_service = RetrievalExplanationService()

    def ingest_document(self, title: str, text: str, metadata: dict | None = None):
        document, chunks = self.ingestion_service.ingest(title, text, metadata)
        # Re-index over every stored chunk (not just the new ones) so search
        # stays correct across multiple ingested documents.
        self.hybrid_retrieval_service.index(self.chunk_repository.list_all())
        return document, chunks

    def search(self, query: str, top_k: int):
        return self.hybrid_retrieval_service.search(query, top_k)

    def ask(self, query: str, top_k: int):
        evidence = self.search(query, top_k)
        answer = self.grounded_generation_service.generate_answer(query, evidence)
        return answer, evidence

    def explain_search(self, query: str, top_k: int):
        results = self.search(query, top_k)
        explanations = self.explanation_service.explain(query, results)
        return list(zip(results, explanations))

    def resolve_entities(self):
        chunks = self.chunk_repository.list_all()
        mentions = self.entity_extraction_service.extract(chunks)
        return self.entity_resolution_service.resolve(mentions)


_container: Container | None = None


def get_container() -> Container:
    """FastAPI dependency returning the process-wide Container singleton.

    Built lazily (rather than at import time) so tests can install a
    Container with a fake LLMClient via `set_container` before the first
    request creates the real one.
    """

    global _container
    if _container is None:
        _container = Container()
    return _container


def set_container(container: Container) -> None:
    global _container
    _container = container
