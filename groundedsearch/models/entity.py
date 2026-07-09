import uuid

from pydantic import BaseModel, Field


class EntityMention(BaseModel):
    """A single occurrence of a named entity surface form within a chunk."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    chunk_id: str
    document_id: str
    text: str


class ResolvedEntity(BaseModel):
    """A canonical entity produced by clustering EntityMentions that refer to
    the same real-world thing (aliases, abbreviations, casing variants)."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    canonical_name: str
    mention_ids: list[str]
    surface_forms: list[str]
    document_ids: list[str]
