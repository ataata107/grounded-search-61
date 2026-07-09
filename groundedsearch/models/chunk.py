import uuid

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrievable unit of text produced by splitting a Document."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    position: int
    text: str
    start_word: int
    end_word: int
