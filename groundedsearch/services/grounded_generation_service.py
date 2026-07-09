import re

from groundedsearch.clients.llm_client import LLMClient
from groundedsearch.config.settings import settings
from groundedsearch.models.answer import GroundedAnswer
from groundedsearch.models.retrieval_result import RetrievalResult
from groundedsearch.prompts.grounded_answer_prompt import build_grounded_answer_prompt

_CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")
_NO_EVIDENCE_MARKER = "NO_EVIDENCE"


class GroundedGenerationService:
    """Generates answers that are grounded in, and cite, retrieved evidence.

    The LLM is trusted to draft an answer with citations, but not trusted to
    have cited real evidence - every citation is checked against the actual
    set of retrieved chunk ids before the answer is considered grounded, and
    a hallucinated citation is dropped rather than presented as valid.
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm_client = llm_client

    def generate_answer(
        self, query: str, evidence: list[RetrievalResult]
    ) -> GroundedAnswer:
        if not evidence:
            return self._no_evidence_answer()

        prompt = build_grounded_answer_prompt(query, evidence)
        response = self._llm_client.generate(prompt).strip()

        if response == _NO_EVIDENCE_MARKER:
            return self._no_evidence_answer()

        valid_chunk_ids = {result.chunk.id for result in evidence}
        cited_ids = _CITATION_PATTERN.findall(response)
        verified_citations = [
            chunk_id for chunk_id in dict.fromkeys(cited_ids) if chunk_id in valid_chunk_ids
        ]

        return GroundedAnswer(
            answer=response,
            citations=verified_citations,
            is_grounded=len(verified_citations) > 0,
        )

    def _no_evidence_answer(self) -> GroundedAnswer:
        return GroundedAnswer(
            answer=settings.no_evidence_answer, citations=[], is_grounded=False
        )
