from pydantic import BaseModel


class RetrievalExplanation(BaseModel):
    """Explains why a retrieved chunk matched a query, in terms a user (not
    just a ranking model) can inspect: which query terms actually appear in
    the chunk, and what fraction of the query they cover.
    """

    chunk_id: str
    matched_terms: list[str]
    query_term_count: int
    coverage_ratio: float
    summary: str
