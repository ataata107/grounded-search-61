from fastapi import APIRouter, Depends

from groundedsearch.controllers.dependencies import Container, get_container
from groundedsearch.controllers.schemas import (
    AskRequest,
    AskResponse,
    EntitiesResponse,
    ExplainedSearchResultItem,
    ExplainRequest,
    ExplainResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    ResolvedEntityResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)
from groundedsearch.models.retrieval_result import RetrievalResult

router = APIRouter()


def _to_result_item(result: RetrievalResult) -> SearchResultItem:
    return SearchResultItem(
        chunk_id=result.chunk.id,
        document_id=result.chunk.document_id,
        text=result.chunk.text,
        score=result.score,
    )


@router.post("/documents", response_model=IngestDocumentResponse)
def ingest_document(
    request: IngestDocumentRequest, container: Container = Depends(get_container)
) -> IngestDocumentResponse:
    document, chunks = container.ingest_document(request.title, request.text, request.metadata)
    return IngestDocumentResponse(document_id=document.id, chunk_count=len(chunks))


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, container: Container = Depends(get_container)) -> SearchResponse:
    results = container.search(request.query, request.top_k)
    return SearchResponse(results=[_to_result_item(r) for r in results])


@router.post("/search/explain", response_model=ExplainResponse)
def explain_search(
    request: ExplainRequest, container: Container = Depends(get_container)
) -> ExplainResponse:
    paired = container.explain_search(request.query, request.top_k)
    return ExplainResponse(
        results=[
            ExplainedSearchResultItem(
                chunk_id=result.chunk.id,
                document_id=result.chunk.document_id,
                text=result.chunk.text,
                score=result.score,
                matched_terms=explanation.matched_terms,
                coverage_ratio=explanation.coverage_ratio,
                summary=explanation.summary,
            )
            for result, explanation in paired
        ]
    )


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, container: Container = Depends(get_container)) -> AskResponse:
    answer, evidence = container.ask(request.query, request.top_k)
    return AskResponse(
        answer=answer.answer,
        citations=answer.citations,
        is_grounded=answer.is_grounded,
        evidence=[_to_result_item(r) for r in evidence],
    )


@router.get("/entities", response_model=EntitiesResponse)
def list_entities(container: Container = Depends(get_container)) -> EntitiesResponse:
    resolved_entities = container.resolve_entities()
    return EntitiesResponse(
        entities=[
            ResolvedEntityResponse(
                id=entity.id,
                canonical_name=entity.canonical_name,
                surface_forms=entity.surface_forms,
                document_ids=entity.document_ids,
            )
            for entity in resolved_entities
        ]
    )
