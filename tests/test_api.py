from fastapi.testclient import TestClient

from groundedsearch.app import create_app
from groundedsearch.clients.llm_client import LLMClient


class FakeLLMClient(LLMClient):
    """Returns a fixed response and records the prompt, so API tests can
    exercise the /ask route end-to-end without a network call."""

    def __init__(self, response: str):
        self.response = response
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response


def make_client(llm_client: LLMClient | None = None) -> TestClient:
    return TestClient(create_app(llm_client=llm_client or FakeLLMClient("NO_EVIDENCE")))


def test_ingest_document_returns_chunk_count():
    client = make_client()

    response = client.post(
        "/documents",
        json={"title": "Policy", "text": "word " * 500, "metadata": {"source": "test"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"]
    assert body["chunk_count"] > 1


def test_search_finds_ingested_content():
    client = make_client()
    client.post("/documents", json={"title": "Doc", "text": "The refund window is 30 days."})

    response = client.post("/search", json={"query": "refund window", "top_k": 3})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1
    assert "refund window" in results[0]["text"]


def test_search_before_any_ingestion_returns_empty_results():
    client = make_client()

    response = client.post("/search", json={"query": "anything"})

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_ask_with_no_evidence_returns_ungrounded_answer_without_calling_llm():
    fake_llm = FakeLLMClient("should never be seen")
    client = make_client(fake_llm)

    response = client.post("/ask", json={"query": "What is the refund window?"})

    assert response.status_code == 200
    body = response.json()
    assert body["is_grounded"] is False
    assert body["citations"] == []
    assert fake_llm.last_prompt is None


def test_ask_returns_grounded_answer_with_verified_citation():
    fake_llm = FakeLLMClient("placeholder, overwritten once the chunk id is known")
    client = make_client(fake_llm)
    client.post("/documents", json={"title": "Doc", "text": "The refund window is 30 days."})
    chunk_id = client.post(
        "/search", json={"query": "refund window", "top_k": 1}
    ).json()["results"][0]["chunk_id"]
    fake_llm.response = f"The refund window is 30 days. [{chunk_id}]"

    response = client.post("/ask", json={"query": "What is the refund window?"})

    body = response.json()
    assert body["is_grounded"] is True
    assert body["citations"] == [chunk_id]
    assert len(body["evidence"]) >= 1


def test_explain_search_reports_matched_terms():
    client = make_client()
    client.post("/documents", json={"title": "Doc", "text": "The refund window is 30 days."})

    response = client.post("/search/explain", json={"query": "refund window", "top_k": 3})

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1
    assert set(results[0]["matched_terms"]) == {"refund", "window"}
    assert results[0]["coverage_ratio"] == 1.0
    assert "refund" in results[0]["summary"]


def test_explain_search_before_any_ingestion_returns_empty_results():
    client = make_client()

    response = client.post("/search/explain", json={"query": "anything"})

    assert response.status_code == 200
    assert response.json()["results"] == []


def test_entities_endpoint_resolves_aliases_across_documents():
    client = make_client()
    client.post(
        "/documents",
        json={
            "title": "Doc A",
            "text": "International Business Machines Corporation announced a new product.",
        },
    )
    client.post(
        "/documents",
        json={"title": "Doc B", "text": "IBM continues to invest in research."},
    )

    response = client.get("/entities")

    assert response.status_code == 200
    entities = response.json()["entities"]
    matching = [e for e in entities if "IBM" in e["surface_forms"]]
    assert len(matching) == 1
    assert len(matching[0]["document_ids"]) == 2
