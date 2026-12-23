import pathlib
import uuid

import httpx
import pytest

import main
from core.db_async import get_db
from core.dependencies import get_fetcher_service, get_llm_client
from core.llm import LLMUnavailableError

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


class FakeFetcher:
    def __init__(self, html: str) -> None:
        self.html = html

    async def fetch(self, url: str) -> str:
        return self.html


class FakeLLMClient:
    """Same role as in test_retrieval.py: canned answer instead of a real
    API call, plus the ADR-0002 transaction check baked into every use."""

    def __init__(self, session, answer: str = "canned answer", error: Exception | None = None) -> None:
        self._session = session
        self.answer = answer
        self.error = error

    async def generate_answer(self, question: str, chunks: list) -> str:
        assert not self._session.in_transaction(), (
            "LLM call must not run inside an open transaction (ADR-0002)"
        )
        if self.error is not None:
            raise self.error
        return self.answer


@pytest.fixture(scope="module")
async def client():
    async with main.lifespan(main.app):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


@pytest.fixture
async def api_client(client, session):
    async def override_get_db():
        yield session

    main.app.dependency_overrides[get_db] = override_get_db
    yield client
    main.app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def set_fake_llm(session):
    def _set(answer: str = "canned answer", error: Exception | None = None) -> FakeLLMClient:
        fake = FakeLLMClient(session, answer=answer, error=error)
        main.app.dependency_overrides[get_llm_client] = lambda: fake
        return fake

    yield _set
    main.app.dependency_overrides.pop(get_llm_client, None)


async def _seed_document(api_client) -> dict:
    html = (FIXTURES / "query-params.html").read_text()
    main.app.dependency_overrides[get_fetcher_service] = lambda: FakeFetcher(html)

    source_resp = await api_client.post("/api/v1/sources", json={"name": "FastAPI docs"})
    source = source_resp.json()
    await api_client.post(
        f"/api/v1/sources/{source['id']}/documents",
        json={"url": "https://fastapi.tiangolo.com/tutorial/query-params/"},
    )

    main.app.dependency_overrides.pop(get_fetcher_service, None)
    return source


async def test_ask_question_happy_path(api_client, set_fake_llm):
    await _seed_document(api_client)
    set_fake_llm(answer="the answer")

    response = await api_client.post("/api/v1/query", json={"question": "How do I declare a query parameter?"})

    assert response.status_code == 200
    body = response.json()
    assert uuid.UUID(body["query_id"])
    assert body["answer"] == "the answer"
    assert body["cache_hit"] is False
    assert body["latency_ms"] >= 0
    assert len(body["sources"]) > 0
    source = body["sources"][0]
    assert source["title"] == "Query Parameters"
    assert source["url"] == "https://fastapi.tiangolo.com/tutorial/query-params/"
    assert source["heading_path"]


async def test_ask_question_empty_question_returns_422(api_client, set_fake_llm):
    set_fake_llm()
    response = await api_client.post("/api/v1/query", json={"question": ""})
    assert response.status_code == 422


async def test_ask_question_llm_unavailable_returns_503(api_client, set_fake_llm):
    await _seed_document(api_client)
    set_fake_llm(error=LLMUnavailableError("upstream error 500"))

    response = await api_client.post("/api/v1/query", json={"question": "anything?"})

    assert response.status_code == 503


async def test_ask_question_filters_by_source_ids(api_client, set_fake_llm):
    source_a = await _seed_document(api_client)
    set_fake_llm()

    other_source_resp = await api_client.post("/api/v1/sources", json={"name": "Other docs"})
    other_source = other_source_resp.json()

    response = await api_client.post(
        "/api/v1/query",
        json={"question": "anything?", "source_ids": [other_source["id"]]},
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []  # nothing indexed under "Other docs"

    response_a = await api_client.post(
        "/api/v1/query",
        json={"question": "anything?", "source_ids": [source_a["id"]]},
    )
    assert len(response_a.json()["sources"]) > 0


async def test_get_query_returns_200(api_client, set_fake_llm):
    await _seed_document(api_client)
    set_fake_llm(answer="the answer")

    ask_response = await api_client.post("/api/v1/query", json={"question": "anything?"})
    query_id = ask_response.json()["query_id"]

    response = await api_client.get(f"/api/v1/query/{query_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "anything?"
    assert body["answer"] == "the answer"
    assert "sources" not in body


async def test_get_query_missing_returns_404(api_client):
    response = await api_client.get(f"/api/v1/query/{uuid.uuid4()}")
    assert response.status_code == 404
