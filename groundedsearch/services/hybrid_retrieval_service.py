from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.retrieval_service import RetrievalService


class HybridRetrievalService:
    """Fuses rankings from multiple retrieval strategies via Reciprocal Rank
    Fusion (RRF).

    RRF combines ranked lists using only rank position, not raw scores, so it
    stays meaningful when the underlying strategies produce scores on
    unrelated scales (e.g. TF-IDF cosine similarity vs. an LSA-embedding
    cosine similarity).
    """

    def __init__(self, retrieval_services: list[RetrievalService], rrf_k: int = 60) -> None:
        if not retrieval_services:
            raise ValueError("at least one retrieval service is required")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self._retrieval_services = retrieval_services
        self._rrf_k = rrf_k

    def index(self, chunks: list[Chunk]) -> None:
        for service in self._retrieval_services:
            service.index(chunks)

    def search(self, query: str, top_k: int, candidates_per_service: int = 50) -> list[RetrievalResult]:
        fused_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        for service in self._retrieval_services:
            for rank, result in enumerate(service.search(query, candidates_per_service), start=1):
                chunk_by_id[result.chunk.id] = result.chunk
                fused_scores[result.chunk.id] = fused_scores.get(result.chunk.id, 0.0) + 1.0 / (
                    self._rrf_k + rank
                )

        ranked_ids = sorted(fused_scores, key=lambda chunk_id: fused_scores[chunk_id], reverse=True)[:top_k]
        return [RetrievalResult(chunk=chunk_by_id[cid], score=fused_scores[cid]) for cid in ranked_ids]
