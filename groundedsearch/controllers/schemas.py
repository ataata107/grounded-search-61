from pydantic import BaseModel, Field

from groundedsearch.config.settings import settings


class IngestDocumentRequest(BaseModel):
    """Request body for ingesting a document via the API."""

    title: str = ""
    text: str
    metadata: dict = Field(default_factory=dict)


class IngestDocumentResponse(BaseModel):
    document_id: str
    chunk_count: int


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default_factory=lambda: settings.default_top_k, gt=0)


class SearchResultItem(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchResultItem]


class AskRequest(BaseModel):
    query: str
    top_k: int = Field(default_factory=lambda: settings.default_top_k, gt=0)


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    is_grounded: bool
    evidence: list[SearchResultItem]


class ExplainRequest(BaseModel):
    query: str
    top_k: int = Field(default_factory=lambda: settings.default_top_k, gt=0)


class ExplainedSearchResultItem(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    matched_terms: list[str]
    coverage_ratio: float
    summary: str


class ExplainResponse(BaseModel):
    results: list[ExplainedSearchResultItem]


class ResolvedEntityResponse(BaseModel):
    id: str
    canonical_name: str
    surface_forms: list[str]
    document_ids: list[str]


class EntitiesResponse(BaseModel):
    entities: list[ResolvedEntityResponse]
