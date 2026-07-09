from groundedsearch.models.chunk import Chunk
from groundedsearch.services.sparse_retrieval_service import SparseRetrievalService


def make_chunk(text: str, position: int = 0) -> Chunk:
    return Chunk(document_id="doc-1", position=position, text=text, start_word=0, end_word=len(text.split()))


def test_search_ranks_exact_term_match_first():
    service = SparseRetrievalService()
    chunks = [
        make_chunk("General overview of enterprise search architecture", 0),
        make_chunk("Contract clause ACME-4471 governs renewal terms", 1),
        make_chunk("Discussion of unrelated quarterly budget planning", 2),
    ]
    service.index(chunks)

    results = service.search("ACME-4471 renewal", top_k=3)

    assert results[0].chunk.text == chunks[1].text
    assert results[0].score > 0
    assert all(r.score > 0 for r in results)
    assert results == sorted(results, key=lambda r: r.score, reverse=True)


def test_search_returns_empty_for_empty_index():
    service = SparseRetrievalService()
    service.index([])

    assert service.search("anything", top_k=5) == []


def test_search_excludes_zero_score_chunks():
    service = SparseRetrievalService()
    chunks = [make_chunk("apples and oranges", 0), make_chunk("completely different topic", 1)]
    service.index(chunks)

    results = service.search("apples", top_k=5)

    assert len(results) == 1
    assert results[0].chunk.text == chunks[0].text
