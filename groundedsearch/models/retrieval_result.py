from pydantic import BaseModel

from groundedsearch.models.chunk import Chunk


class RetrievalResult(BaseModel):
    """A chunk ranked by a retrieval strategy, with its relevance score."""

    chunk: Chunk
    score: float
