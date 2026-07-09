import math

import pytest

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.evaluation_service import RetrievalEvaluationService


def make_result(chunk_id: str, score: float = 1.0) -> RetrievalResult:
    chunk = Chunk(id=chunk_id, document_id="doc-1", position=0, text=chunk_id, start_word=0, end_word=1)
    return RetrievalResult(chunk=chunk, score=score)


def test_evaluate_computes_precision_recall_mrr_and_ndcg():
    # Ranked a, b, c, d, e with relevant = {b, d}. Top-3: a, b, c -> 1 hit (b) at rank 2.
    results = [make_result(cid) for cid in "abcde"]
    service = RetrievalEvaluationService()

    metrics = service.evaluate(results, relevant_chunk_ids={"b", "d"}, k=3)

    assert metrics.precision_at_k == pytest.approx(1 / 3)
    assert metrics.recall_at_k == pytest.approx(1 / 2)
    assert metrics.reciprocal_rank == pytest.approx(1 / 2)
    # DCG = 1/log2(3) (hit at rank 2). IDCG for 2 ideal hits in top 3 = 1/log2(2) + 1/log2(3).
    expected_dcg = 1 / math.log2(3)
    expected_idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert metrics.ndcg_at_k == pytest.approx(expected_dcg / expected_idcg)


def test_evaluate_perfect_ranking_has_ndcg_of_one():
    results = [make_result(cid) for cid in "abc"]

    metrics = RetrievalEvaluationService().evaluate(results, relevant_chunk_ids={"a", "b"}, k=3)

    assert metrics.reciprocal_rank == 1.0
    assert metrics.ndcg_at_k == pytest.approx(1.0)


def test_evaluate_no_relevant_chunks_retrieved_scores_zero():
    results = [make_result(cid) for cid in "xyz"]

    metrics = RetrievalEvaluationService().evaluate(results, relevant_chunk_ids={"a"}, k=3)

    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0
    assert metrics.reciprocal_rank == 0.0
    assert metrics.ndcg_at_k == 0.0


def test_evaluate_truncates_to_k_even_with_more_results():
    results = [make_result(cid) for cid in "abcde"]

    metrics = RetrievalEvaluationService().evaluate(results, relevant_chunk_ids={"e"}, k=2)

    assert metrics.precision_at_k == 0.0
    assert metrics.recall_at_k == 0.0


def test_evaluate_rejects_non_positive_k():
    with pytest.raises(ValueError):
        RetrievalEvaluationService().evaluate([make_result("a")], relevant_chunk_ids={"a"}, k=0)


def test_evaluate_rejects_empty_relevant_set():
    with pytest.raises(ValueError):
        RetrievalEvaluationService().evaluate([make_result("a")], relevant_chunk_ids=set(), k=1)


def test_evaluate_batch_averages_across_queries():
    perfect_hit = ([make_result("a")], {"a"})
    total_miss = ([make_result("z")], {"a"})

    metrics = RetrievalEvaluationService().evaluate_batch([perfect_hit, total_miss], k=1)

    assert metrics.precision_at_k == pytest.approx(0.5)
    assert metrics.reciprocal_rank == pytest.approx(0.5)


def test_evaluate_batch_rejects_empty_input():
    with pytest.raises(ValueError):
        RetrievalEvaluationService().evaluate_batch([], k=1)
