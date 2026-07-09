import pytest

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.hybrid_retrieval_service import HybridRetrievalService
from groundedsearch.services.retrieval_service import RetrievalService


class FakeRetrievalService(RetrievalService):
    """Returns a fixed, pre-ranked result list regardless of query, so fusion
    math can be tested independent of any real scoring strategy."""

    def __init__(self, ranked_chunks: list[Chunk]):
        self._ranked_chunks = ranked_chunks
        self.indexed_with: list[Chunk] | None = None

    def index(self, chunks: list[Chunk]) -> None:
        self.indexed_with = list(chunks)

    def search(self, query: str, top_k: int) -> list[RetrievalResult]:
        return [
            RetrievalResult(chunk=chunk, score=1.0 - i * 0.1)
            for i, chunk in enumerate(self._ranked_chunks[:top_k])
        ]


def make_chunk(chunk_id: str) -> Chunk:
    return Chunk(id=chunk_id, document_id="doc-1", position=0, text=chunk_id, start_word=0, end_word=1)


def test_index_delegates_to_all_services():
    chunk_a, chunk_b = make_chunk("a"), make_chunk("b")
    service_1 = FakeRetrievalService([chunk_a])
    service_2 = FakeRetrievalService([chunk_b])
    hybrid = HybridRetrievalService([service_1, service_2])

    hybrid.index([chunk_a, chunk_b])

    assert service_1.indexed_with == [chunk_a, chunk_b]
    assert service_2.indexed_with == [chunk_a, chunk_b]


def test_search_boosts_chunk_ranked_by_both_services():
    chunk_a, chunk_b, chunk_c = make_chunk("a"), make_chunk("b"), make_chunk("c")
    # chunk_a is rank 1 in both services; chunk_b only appears in service_1.
    service_1 = FakeRetrievalService([chunk_a, chunk_b])
    service_2 = FakeRetrievalService([chunk_a, chunk_c])
    hybrid = HybridRetrievalService([service_1, service_2], rrf_k=60)

    results = hybrid.search("query", top_k=3)

    assert results[0].chunk.id == "a"
    # chunk_a appears at rank 1 in both lists: score = 2 * 1/(60+1)
    assert results[0].score == pytest.approx(2 / 61)
    result_ids = [r.chunk.id for r in results]
    assert set(result_ids) == {"a", "b", "c"}


def test_search_respects_top_k():
    chunks = [make_chunk(str(i)) for i in range(5)]
    service = FakeRetrievalService(chunks)
    hybrid = HybridRetrievalService([service])

    results = hybrid.search("query", top_k=2)

    assert len(results) == 2


def test_requires_at_least_one_retrieval_service():
    with pytest.raises(ValueError):
        HybridRetrievalService([])


def test_requires_positive_rrf_k():
    with pytest.raises(ValueError):
        HybridRetrievalService([FakeRetrievalService([])], rrf_k=0)
