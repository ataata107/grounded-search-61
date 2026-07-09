import pytest

from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.explanation_service import RetrievalExplanationService


def make_result(chunk_id: str, text: str, score: float = 1.0) -> RetrievalResult:
    chunk = Chunk(id=chunk_id, document_id="doc-1", position=0, text=text, start_word=0, end_word=1)
    return RetrievalResult(chunk=chunk, score=score)


def test_explain_reports_matched_terms_and_coverage():
    service = RetrievalExplanationService()
    result = make_result("c1", "Acme Corp signed a merger agreement with Globex Inc.")

    [explanation] = service.explain("merger agreement Globex", [result])

    assert explanation.chunk_id == "c1"
    assert explanation.matched_terms == ["agreement", "globex", "merger"]
    assert explanation.query_term_count == 3
    assert explanation.coverage_ratio == pytest.approx(1.0)
    assert "3/3" in explanation.summary


def test_explain_handles_partial_match():
    service = RetrievalExplanationService()
    result = make_result("c1", "The merger agreement was finalized last week.")

    [explanation] = service.explain("merger agreement Globex", [result])

    assert explanation.matched_terms == ["agreement", "merger"]
    assert explanation.coverage_ratio == pytest.approx(2 / 3)


def test_explain_handles_no_match_falls_back_to_semantic_note():
    service = RetrievalExplanationService()
    result = make_result("c1", "This chunk shares no lexical overlap with the query at all.")

    [explanation] = service.explain("xylophone quasar", [result])

    assert explanation.matched_terms == []
    assert explanation.coverage_ratio == 0.0
    assert "semantic similarity" in explanation.summary


def test_explain_ignores_stopwords_in_query():
    service = RetrievalExplanationService()
    result = make_result("c1", "The contract covers indemnification clauses.")

    [explanation] = service.explain("the and of indemnification", [result])

    assert explanation.query_term_count == 1
    assert explanation.matched_terms == ["indemnification"]
    assert explanation.coverage_ratio == pytest.approx(1.0)


def test_explain_empty_query_has_zero_terms():
    service = RetrievalExplanationService()
    result = make_result("c1", "Some chunk text.")

    [explanation] = service.explain("the of and", [result])

    assert explanation.query_term_count == 0
    assert explanation.coverage_ratio == 0.0
    assert explanation.summary == "Query had no scorable terms."


def test_explain_processes_multiple_results_independently():
    service = RetrievalExplanationService()
    result_a = make_result("a", "alpha beta gamma")
    result_b = make_result("b", "delta epsilon zeta")

    explanations = service.explain("alpha zeta", [result_a, result_b])

    by_id = {e.chunk_id: e for e in explanations}
    assert by_id["a"].matched_terms == ["alpha"]
    assert by_id["b"].matched_terms == ["zeta"]
