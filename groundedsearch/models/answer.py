from pydantic import BaseModel


class GroundedAnswer(BaseModel):
    """An LLM-generated answer whose citations have been checked against evidence."""

    answer: str
    citations: list[str]
    is_grounded: bool
