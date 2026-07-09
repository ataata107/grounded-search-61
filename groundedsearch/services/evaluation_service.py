import math

from groundedsearch.models.evaluation import RetrievalMetrics
from groundedsearch.models.retrieval_result import RetrievalResult


class RetrievalEvaluationService:
    """Scores a retrieval strategy's ranked output against known-relevant
    chunk ids, so retrieval quality is a measured number rather than a
    subjective impression.

    Relevance judgments here are binary (a chunk either is or isn't relevant
    to the query) rather than graded, since none of the retrieval services in
    this project produce graded relevance labels.
    """

    def evaluate(
        self, results: list[RetrievalResult], relevant_chunk_ids: set[str], k: int
    ) -> RetrievalMetrics:
        if k <= 0:
            raise ValueError("k must be positive")
        if not relevant_chunk_ids:
            raise ValueError("relevant_chunk_ids must not be empty")

        top_k_ids = [result.chunk.id for result in results[:k]]
        relevant_retrieved = [chunk_id for chunk_id in top_k_ids if chunk_id in relevant_chunk_ids]

        return RetrievalMetrics(
            precision_at_k=len(relevant_retrieved) / k,
            recall_at_k=len(relevant_retrieved) / len(relevant_chunk_ids),
            reciprocal_rank=self._reciprocal_rank(top_k_ids, relevant_chunk_ids),
            ndcg_at_k=self._ndcg_at_k(top_k_ids, relevant_chunk_ids),
        )

    def evaluate_batch(
        self, per_query_results: list[tuple[list[RetrievalResult], set[str]]], k: int
    ) -> RetrievalMetrics:
        """Averages metrics across multiple (results, relevant_chunk_ids)
        query judgments, giving a single quality snapshot for a whole
        evaluation set instead of one query at a time."""
        if not per_query_results:
            raise ValueError("per_query_results must not be empty")

        per_query_metrics = [
            self.evaluate(results, relevant_chunk_ids, k)
            for results, relevant_chunk_ids in per_query_results
        ]
        count = len(per_query_metrics)
        return RetrievalMetrics(
            precision_at_k=sum(m.precision_at_k for m in per_query_metrics) / count,
            recall_at_k=sum(m.recall_at_k for m in per_query_metrics) / count,
            reciprocal_rank=sum(m.reciprocal_rank for m in per_query_metrics) / count,
            ndcg_at_k=sum(m.ndcg_at_k for m in per_query_metrics) / count,
        )

    @staticmethod
    def _reciprocal_rank(top_k_ids: list[str], relevant_chunk_ids: set[str]) -> float:
        for rank, chunk_id in enumerate(top_k_ids, start=1):
            if chunk_id in relevant_chunk_ids:
                return 1.0 / rank
        return 0.0

    @staticmethod
    def _ndcg_at_k(top_k_ids: list[str], relevant_chunk_ids: set[str]) -> float:
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, chunk_id in enumerate(top_k_ids, start=1)
            if chunk_id in relevant_chunk_ids
        )
        ideal_hit_count = min(len(relevant_chunk_ids), len(top_k_ids))
        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hit_count + 1))
        return dcg / ideal_dcg if ideal_dcg > 0 else 0.0
