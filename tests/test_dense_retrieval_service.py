import pytest

from groundedsearch.models.chunk import Chunk
from groundedsearch.services.dense_retrieval_service import DenseRetrievalService


def make_chunk(text: str, position: int = 0) -> Chunk:
    return Chunk(document_id="doc-1", position=position, text=text, start_word=0, end_word=len(text.split()))


def test_search_ranks_relevant_chunk_first():
    service = DenseRetrievalService(embedding_dim=2)
    chunks = [
        make_chunk("The renewal clause governs contract termination dates", 0),
        make_chunk("Quarterly budget planning for the finance department", 1),
        make_chunk("Termination and renewal terms in enterprise contracts", 2),
        make_chunk("A recipe for baking sourdough bread at home", 3),
        make_chunk("Financial forecasting models for next fiscal year", 4),
    ]
    service.index(chunks)

    results = service.search("contract renewal termination", top_k=5)

    assert results
    assert results[0].chunk.text in {chunks[0].text, chunks[2].text}
    assert results == sorted(results, key=lambda r: r.score, reverse=True)


def test_search_falls_back_gracefully_for_single_chunk_corpus():
    service = DenseRetrievalService(embedding_dim=100)
    chunks = [make_chunk("A lone chunk with a few words in it", 0)]
    service.index(chunks)

    results = service.search("lone chunk", top_k=5)

    assert len(results) == 1
    assert results[0].chunk.text == chunks[0].text


def test_search_returns_empty_for_empty_index():
    service = DenseRetrievalService()
    service.index([])

    assert service.search("anything", top_k=5) == []


def test_invalid_embedding_dim_rejected():
    with pytest.raises(ValueError):
        DenseRetrievalService(embedding_dim=0)
