"""End-to-end FastAPI tests: upload, auto-tuning, hybrid query, RBAC, quotes, metrics."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import docrag.api as api_module
from docrag.config import Settings
from docrag.retrieval import HashEmbedder, LexicalReranker
from docrag.workspaces import DEFAULT_WORKSPACE_ID, WorkspaceManager


@pytest.fixture()
def client(monkeypatch):
    s = Settings(
        embedding_backend="hash",
        rerank_backend="lexical",
        llm_provider="extractive",
        auto_tune=True,
    )
    mgr = WorkspaceManager(settings=s, embedder=HashEmbedder(dim=128), reranker=LexicalReranker())
    mgr.seed_default_corpus(Path(__file__).resolve().parent.parent / "data" / "corpus", auto_tune=True)
    monkeypatch.setattr(api_module, "_manager", mgr)
    monkeypatch.setattr(api_module, "get_settings", lambda: s)
    with TestClient(api_module.app) as c:
        yield c


def test_health_and_default_workspace(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["default_chunks"] > 5
    ws = client.get(f"/workspaces/{DEFAULT_WORKSPACE_ID}").json()
    assert ws["tuning"]["probes_generated"] >= 5
    assert ws["cleaning"]["tables_preserved"] >= 2


def test_query_returns_exact_verbatim_quote_with_valid_offsets(client):
    r = client.post("/query", json={"question": "How do we resolve ERR-AUTH-401?", "role": "employee"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert body["quotes"]
    by_n = {i + 1: p["text"] for i, p in enumerate(body["passages"])}
    for q in body["quotes"]:
        assert by_n[q["n"]][q["start"] : q["end"]] == q["quote"]
    assert "refresh-jwks" in body["answer"]


def test_query_rbac_blocks_employee_and_allows_executive(client):
    emp = client.post("/query", json={"question": "What is the CEO base salary?", "role": "employee"}).json()
    assert emp["abstained"] is True
    assert emp["trace"]["rbac_filtered"] >= 1

    exe = client.post("/query", json={"question": "What is the CEO base salary?", "role": "executive"}).json()
    assert exe["abstained"] is False
    assert "450,000" in exe["answer"]
    assert exe["trace"]["rbac_filtered"] == 0


def test_query_abstains_on_unanswerable(client):
    body = client.post("/query", json={"question": "Does Meridian Cloud offer dental insurance?"}).json()
    assert body["abstained"] is True
    assert body["quotes"] == []


def test_upload_workspace_dedup_and_query(client):
    doc_a = b"# Support SLA\n\nCritical incidents must be acknowledged within 10 minutes by the primary SRE.\n"
    doc_b = b"# Support Copy\n\nCritical incidents must be acknowledged within 10 minutes by the primary SRE.\n"
    csv_c = b"Tier,Response\nGold,15 minutes\nSilver,4 hours\n"
    resp = client.post(
        "/workspaces/upload",
        data={"name": "Recruiter Test", "access_level": "public", "auto_tune": "true"},
        files=[
            ("files", ("a.md", doc_a, "text/markdown")),
            ("files", ("b.md", doc_b, "text/markdown")),
            ("files", ("sla.csv", csv_c, "text/csv")),
        ],
    )
    assert resp.status_code == 200
    ws = resp.json()
    assert ws["cleaning"]["exact_duplicates_removed"] == 1
    assert ws["cleaning"]["tables_preserved"] == 1
    q = client.post(
        "/query",
        json={"question": "What is the Gold tier response?", "workspace_id": ws["workspace_id"]},
    ).json()
    assert q["abstained"] is False
    assert "15 minutes" in q["answer"]


def test_metrics_endpoint_tracks_queries(client):
    client.post("/query", json={"question": "What is the hotel cap per night?"})
    m = client.get("/metrics").json()
    assert m["queries_total"] >= 1
    assert m["latency_ms"]["p95"] >= 0


def test_ingest_sample_multiformat_pipeline(client):
    resp = client.post("/workspaces/ingest-sample")
    assert resp.status_code == 200
    ws = resp.json()
    assert ws["chunks"] > 0
    names = {d["name"] for d in ws["documents"]}
    assert any(n.endswith(".pdf") for n in names)
    assert any(n.endswith(".docx") for n in names)
    assert any(n.endswith(".csv") for n in names)
    assert ws["tuning"]["selected_target_tokens"] in {128, 256, 384}
