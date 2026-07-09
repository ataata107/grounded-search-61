import re

from groundedsearch.models.explanation import RetrievalExplanation
from groundedsearch.models.retrieval_result import RetrievalResult

_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "with",
    "as",
    "by",
    "that",
    "this",
    "it",
    "from",
    "into",
}

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN_PATTERN.findall(text.lower()) if token not in _STOPWORDS]


class RetrievalExplanationService:
    """Produces a human-readable explanation of why a chunk was retrieved
    for a query.

    Deliberately independent of any specific retrieval strategy's internal
    scoring (TF-IDF weights, SVD components, RRF rank) so it stays valid
    regardless of which strategies are fused upstream by
    `HybridRetrievalService`: it answers the strategy-agnostic question a
    user actually asks - "which of my search terms does this result
    contain?" - rather than exposing opaque similarity scores that don't
    mean anything to someone outside the retrieval system.
    """

    def explain(self, query: str, results: list[RetrievalResult]) -> list[RetrievalExplanation]:
        unique_query_terms = sorted(set(_tokenize(query)))
        query_term_count = len(unique_query_terms)

        explanations = []
        for result in results:
            chunk_terms = set(_tokenize(result.chunk.text))
            matched = [term for term in unique_query_terms if term in chunk_terms]
            coverage_ratio = len(matched) / query_term_count if query_term_count else 0.0
            explanations.append(
                RetrievalExplanation(
                    chunk_id=result.chunk.id,
                    matched_terms=matched,
                    query_term_count=query_term_count,
                    coverage_ratio=coverage_ratio,
                    summary=self._build_summary(matched, query_term_count),
                )
            )
        return explanations

    @staticmethod
    def _build_summary(matched: list[str], query_term_count: int) -> str:
        if query_term_count == 0:
            return "Query had no scorable terms."
        if not matched:
            return "No query terms matched directly; ranked via semantic similarity only."
        return f"Matched {len(matched)}/{query_term_count} query term(s): {', '.join(matched)}."
