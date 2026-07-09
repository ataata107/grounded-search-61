from fastapi import FastAPI

from groundedsearch.clients.llm_client import LLMClient
from groundedsearch.controllers.dependencies import Container, set_container
from groundedsearch.controllers.search_controller import router


def create_app(llm_client: LLMClient | None = None) -> FastAPI:
    """Builds the FastAPI app with a freshly-wired Container.

    Accepting an optional `llm_client` lets callers (tests, or an
    alternative deployment) supply a fake or differently-configured client
    without touching route/service code.
    """

    set_container(Container(llm_client=llm_client))

    app = FastAPI(
        title="Grounded Search",
        description=(
            "Hybrid retrieval, cross-document entity resolution, and "
            "citation-grounded answer generation over ingested documents."
        ),
    )
    app.include_router(router)
    return app


app = create_app()
