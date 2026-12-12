"""API tests (FastAPI TestClient). Fully offline via in-memory backend."""

import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.config import Settings
from src.embeddings import LocalHashEmbedding
from src.retrieval import InMemoryRetriever


@pytest.fixture()
def client(monkeypatch):
    """TestClient with a fresh seeded in-memory retriever."""
    settings = Settings(embedding_dim=64)
    retriever = InMemoryRetriever(embedder=LocalHashEmbedding(dim=64))
    retriever.add_chunks(
        texts=[
            "Employees receive 20 vacation days per year with monthly accrual.",
            "The Team plan costs USD 12 per user per month.",
        ],
        sources=["handbook.md", "faq.md"],
        sections=["Time Off", "Pricing"],
    )
    monkeypatch.setattr(api_module, "_retriever", retriever)
    monkeypatch.setattr(api_module, "_seed_sample_docs", lambda: 0)
    with TestClient(api_module.app) as c:
        yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_stats_reports_backend(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    assert resp.json()["backend"] == "InMemoryRetriever"
    assert resp.json()["chunks"] == 2


def test_query_returns_cited_answer(client):
    resp = client.post("/query", json={"question": "How many vacation days?", "top_k": 2})
    assert resp.status_code == 200
    body = resp.json()
    assert "20" in body["answer"]
    assert body["abstained"] is False
    assert len(body["passages"]) >= 1
    assert body["passages"][0]["source"] == "handbook.md"


def test_query_validates_short_question(client):
    resp = client.post("/query", json={"question": "ab"})
    assert resp.status_code == 422


def test_ingest_adds_chunks(client):
    md = "## Travel\n\nHotel cap is USD 180 per night for all employees."
    resp = client.post("/ingest", json={"markdown": md, "source": "policy.md"})
    assert resp.status_code == 200
    assert resp.json()["chunks_added"] >= 1
    # New content is retrievable
    q = client.post("/query", json={"question": "What is the hotel cap?", "top_k": 3})
    assert "180" in q.json()["answer"]


def test_ingest_rejects_empty(client):
    resp = client.post("/ingest", json={"markdown": "   ", "source": "empty.md"})
    assert resp.status_code == 400


def test_ingest_disabled_on_public_demos(client, monkeypatch):
    monkeypatch.setenv("DISABLE_INGEST", "1")
    resp = client.post("/ingest", json={"markdown": "## X\n\nY", "source": "evil.md"})
    assert resp.status_code == 403


def test_question_max_length(client):
    resp = client.post("/query", json={"question": "x" * 2001})
    assert resp.status_code == 422


def test_answer_mock_extracts_cited(client):
    passages = [{"text": "# Travel\n\nHotel cap is USD 180 per night for all employees.", "source": "mine.md", "section": "Travel", "score": 1.0}]
    resp = client.post("/answer", json={"question": "What is the hotel cap?", "passages": passages})
    assert resp.status_code == 200
    body = resp.json()
    assert "180" in body["answer"]
    assert body["abstained"] is False
    assert body["citations"] == [1]
    assert body["model"] == "mock"


def test_answer_validates_caps(client):
    p = {"text": "Some policy text here.", "source": "s.md", "section": "S", "score": 0.9}
    assert client.post("/answer", json={"question": "Q?", "passages": []}).status_code == 422
    assert client.post("/answer", json={"question": "Q?", "passages": [p] * 9}).status_code == 422
    assert client.post("/answer", json={"question": "x" * 2001, "passages": [p]}).status_code == 422
    big = dict(p, text="y" * 4001)
    assert client.post("/answer", json={"question": "Q?", "passages": [big]}).status_code == 422


def test_query_stream_emits_events(client):
    resp = client.post("/query/stream", json={"question": "Team plan cost?", "top_k": 2})
    assert resp.status_code == 200
    text = resp.text
    assert "passages" in text
    assert "done" in text


def test_cors_allows_browser_origin(client):
    r = client.get("/health", headers={"Origin": "https://tiagoccepp.github.io"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"


# --- grounded quotes ---------------------------------------------------------

def test_query_returns_verbatim_quotes_that_exist_in_passages(client):
    body = client.post("/query", json={"question": "How many vacation days?", "top_k": 2}).json()
    assert body["abstained"] is False and body["quotes"]
    by_n = {i + 1: p["text"] for i, p in enumerate(body["passages"])}
    for q in body["quotes"]:
        assert by_n[q["n"]][q["start"]:q["end"]] == q["quote"]
        assert q["source"] and q["statement"]


def test_query_abstains_with_no_quotes_on_gibberish(client):
    body = client.post("/query", json={"question": "Zqxw kvetch blorpt flarnib?"}).json()
    assert body["abstained"] is True and body["quotes"] == []


def test_answer_endpoint_returns_quotes(client):
    passages = [{"text": "# Travel\n\nHotel cap is USD 180 per night for all employees.", "source": "mine.md", "section": "Travel", "score": 1.0}]
    body = client.post("/answer", json={"question": "What is the hotel cap?", "passages": passages}).json()
    assert body["quotes"][0]["quote"] == "Hotel cap is USD 180 per night for all employees."


def test_stream_emits_quotes_and_real_abstained_flag(client):
    text = client.post("/query/stream", json={"question": "Zqxw kvetch blorpt flarnib?"}).text
    assert "event: quotes" in text and '"abstained": true' in text