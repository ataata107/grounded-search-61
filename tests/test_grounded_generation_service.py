from groundedsearch.clients.llm_client import LLMClient
from groundedsearch.config.settings import settings
from groundedsearch.models.chunk import Chunk
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.services.grounded_generation_service import (
    GroundedGenerationService,
)


class FakeLLMClient(LLMClient):
    """Returns a fixed, canned response regardless of prompt, and records
    whether it was invoked, so tests can assert on both the parsed output
    and on whether the service skipped calling the LLM entirely."""

    def __init__(self, response: str):
        self._response = response
        self.call_count = 0

    def generate(self, prompt: str) -> str:
        self.call_count += 1
        return self._response


def make_evidence(chunk_id: str, text: str) -> RetrievalResult:
    chunk = Chunk(
        id=chunk_id, document_id="doc-1", position=0, text=text, start_word=0, end_word=1
    )
    return RetrievalResult(chunk=chunk, score=1.0)


def test_returns_no_evidence_answer_without_calling_llm_when_no_evidence():
    llm_client = FakeLLMClient(response="should never be returned")
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("What is the policy?", evidence=[])

    assert result.answer == settings.no_evidence_answer
    assert result.citations == []
    assert result.is_grounded is False
    assert llm_client.call_count == 0


def test_returns_no_evidence_answer_when_llm_signals_no_evidence():
    evidence = [make_evidence("chunk-1", "Unrelated text.")]
    llm_client = FakeLLMClient(response="NO_EVIDENCE")
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("What is the policy?", evidence)

    assert result.answer == settings.no_evidence_answer
    assert result.is_grounded is False


def test_valid_citation_is_kept_and_marks_answer_as_grounded():
    evidence = [make_evidence("chunk-1", "The refund window is 30 days.")]
    llm_client = FakeLLMClient(response="The refund window is 30 days. [chunk-1]")
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("What is the refund window?", evidence)

    assert result.citations == ["chunk-1"]
    assert result.is_grounded is True


def test_hallucinated_citation_is_dropped_and_not_grounded():
    evidence = [make_evidence("chunk-1", "The refund window is 30 days.")]
    llm_client = FakeLLMClient(response="The refund window is 90 days. [chunk-99]")
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("What is the refund window?", evidence)

    assert result.citations == []
    assert result.is_grounded is False


def test_duplicate_citations_are_deduplicated_preserving_order():
    evidence = [
        make_evidence("chunk-1", "Fact one."),
        make_evidence("chunk-2", "Fact two."),
    ]
    llm_client = FakeLLMClient(
        response="Fact one. [chunk-1] Fact two. [chunk-2] Related. [chunk-1]"
    )
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("query", evidence)

    assert result.citations == ["chunk-1", "chunk-2"]
    assert result.is_grounded is True


def test_mixed_valid_and_hallucinated_citations_keeps_only_valid_ones():
    evidence = [make_evidence("chunk-1", "Fact one.")]
    llm_client = FakeLLMClient(response="Fact one. [chunk-1] Made up fact. [chunk-2]")
    service = GroundedGenerationService(llm_client)

    result = service.generate_answer("query", evidence)

    assert result.citations == ["chunk-1"]
    assert result.is_grounded is True
