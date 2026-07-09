from pydantic import BaseModel


class RetrievalMetrics(BaseModel):
    """Standard IR quality metrics for a ranked retrieval result, computed
    against a binary relevance judgment (a chunk either is or isn't relevant
    to the query)."""

    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
