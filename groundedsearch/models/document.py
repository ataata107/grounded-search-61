import uuid

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document before it is split into retrievable chunks."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    text: str
    metadata: dict = Field(default_factory=dict)
