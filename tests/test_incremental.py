"""Tests for incremental document lifecycle: A + B merge, O(1) vector reuse, update, delete, and zero stale answers."""

from collections.abc import Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

import docrag.api as api_module
from docrag.config import Settings
from docrag.retrieval import Embedder, HashEmbedder, LexicalReranker
from docrag.workspaces import WorkspaceManager


class CountingEmbedder(Embedder):
    """Wraps HashEmbedder and counts exact texts sent to the embedding model."""

    name = "counting-hash-128"
    max_tokens = 512

    def __init__(self) -> None:
        self._inner = HashEmbedder(dim=128)
        self.calls: int = 0
        self.texts_embedded: int = 0

    def reset_counts(self) -> None:
        self.calls = 0
        self.texts_embedded = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        self.texts_embedded += len(texts)
        return self._inner.embed(texts)


@pytest.fixture()
def tracked_env(monkeypatch):
    s = Settings(
        embedding_backend="hash",
        rerank_backend="lexical",
        llm_provider="extractive",
        auto_tune=False,
    )
    embedder = CountingEmbedder()
    mgr = WorkspaceManager(settings=s, embedder=embedder, reranker=LexicalReranker())
    monkeypatch.setattr(api_module, "_manager", mgr)
    monkeypatch.setattr(api_module, "get_settings", lambda: s)
    with TestClient(api_module.app) as c:
        embedder.reset_counts()
        yield c, embedder, mgr


def test_incremental_add_update_delete_and_replace_without_reembedding_unchanged(tracked_env):
    client, embedder, _ = tracked_env

    # 1) Upload File A to create workspace
    file_a = (
        b"# Engineering Standards\n\n"
        b"## Deployment Window\n\n"
        b"Production deployments run Tuesday through Thursday between 13:00 and 17:00 UTC.\n"
    )
    r_a = client.post(
        "/workspaces/upload",
        data={"name": "Incremental Test", "access_level": "public", "auto_tune": "false"},
        files=[("files", ("a-standards.md", file_a, "text/markdown"))],
    )
    assert r_a.status_code == 200
    ws = r_a.json()
    wid = ws["workspace_id"]
    a_chunks = ws["chunks"]
    assert a_chunks == 1
    assert embedder.texts_embedded == 1

    # 2) Add File B into the SAME workspace -> A's vector MUST be reused (0 re-embeddings of A)
    embedder.reset_counts()
    file_b_v1 = (
        b"# Travel Policy\n\n"
        b"## Flights\n\n"
        b"Flights under 6 hours must use economy class.\n\n"
        b"## Hotel Limit\n\n"
        b"Hotel reimbursement cap is USD 140 per night across all domestic trips.\n"
    )
    r_b1 = client.post(
        f"/workspaces/{wid}/documents",
        data={"access_level": "public"},
        files=[("files", ("b-travel.md", file_b_v1, "text/markdown"))],
    )
    assert r_b1.status_code == 200
    ws_b1 = r_b1.json()
    m_b1 = ws_b1["last_mutation"]
    assert m_b1["docs_added"] == ["b-travel.md"]
    assert m_b1["vectors_reused"] == a_chunks
    assert embedder.texts_embedded == m_b1["vectors_embedded"]
    assert ws_b1["chunks"] == a_chunks + m_b1["vectors_embedded"]

    # Both A and B v1 answer accurately together
    qa = client.post("/query", json={"question": "When do production deployments run?", "workspace_id": wid}).json()
    qb1 = client.post("/query", json={"question": "What is the hotel reimbursement cap?", "workspace_id": wid}).json()
    assert not qa["abstained"] and "13:00" in qa["answer"]
    assert not qb1["abstained"] and "140" in qb1["answer"]

    # 3) Re-uploading identical File B is an O(1) no-op (0 calls to embedder)
    embedder.reset_counts()
    r_noop = client.post(
        f"/workspaces/{wid}/documents",
        data={"access_level": "public"},
        files=[("files", ("b-travel.md", file_b_v1, "text/markdown"))],
    ).json()
    assert r_noop["last_mutation"]["docs_unchanged"] == ["b-travel.md"]
    assert r_noop["last_mutation"]["vectors_embedded"] == 0
    assert embedder.calls == 0

    # 4) Update File B (change hotel cap from 140 -> 275, keep Flights section identical)
    # Use small target_tokens on workspace so Flights and Hotel Limit live in separate chunks
    mgr = api_module.get_manager()
    mgr.get(wid).target_tokens = 24
    mgr._reconcile_workspace(mgr.get(wid), run_tune=False)
    embedder.reset_counts()

    file_b_v2 = (
        b"# Travel Policy\n\n"
        b"## Flights\n\n"
        b"Flights under 6 hours must use economy class.\n\n"
        b"## Hotel Limit\n\n"
        b"Hotel reimbursement cap is USD 275 per night across all domestic trips.\n"
    )
    r_b2 = client.post(
        f"/workspaces/{wid}/documents",
        data={"access_level": "public"},
        files=[("files", ("b-travel.md", file_b_v2, "text/markdown"))],
    ).json()
    m_b2 = r_b2["last_mutation"]
    assert m_b2["docs_updated"] == ["b-travel.md"]
    # Only the 1 changed Hotel Limit chunk was embedded; A + Flights chunk were reused!
    assert m_b2["vectors_embedded"] == 1
    assert embedder.texts_embedded == 1
    assert m_b2["vectors_reused"] >= 2
    assert m_b2["chunks_purged"] == 1

    # Query MUST return 275 and NEVER the stale 140
    qb2 = client.post("/query", json={"question": "What is the hotel reimbursement cap?", "workspace_id": wid}).json()
    assert not qb2["abstained"]
    assert "275" in qb2["answer"]
    assert "140" not in qb2["answer"]
    assert all("140" not in p["text"] for p in qb2["passages"])

    # 5) Delete File B -> 0 embeddings computed, stale chunks purged, hotel query abstains!
    embedder.reset_counts()
    r_del = client.delete(f"/workspaces/{wid}/documents/b-travel.md")
    assert r_del.status_code == 200
    m_del = r_del.json()["last_mutation"]
    assert m_del["docs_deleted"] == ["b-travel.md"]
    assert m_del["vectors_embedded"] == 0
    assert embedder.calls == 0
    assert m_del["chunks_purged"] >= 2

    qb_gone = client.post("/query", json={"question": "What is the hotel reimbursement cap?", "workspace_id": wid}).json()
    assert qb_gone["abstained"] is True

    # File A still works!
    qa_still = client.post("/query", json={"question": "When do production deployments run?", "workspace_id": wid}).json()
    assert not qa_still["abstained"] and "13:00" in qa_still["answer"]

    # 6) Upload replacement File C -> A's vectors reused again, C answers cleanly
    embedder.reset_counts()
    file_c = b"# Lodging Rules 2026\n\n## Cap\n\nCorporate lodging cap is now USD 310 per night.\n"
    r_c = client.post(
        f"/workspaces/{wid}/documents",
        data={"access_level": "public"},
        files=[("files", ("c-lodging.md", file_c, "text/markdown"))],
    ).json()
    assert r_c["last_mutation"]["docs_added"] == ["c-lodging.md"]
    assert r_c["last_mutation"]["vectors_reused"] >= 1
    qc = client.post("/query", json={"question": "What is the corporate lodging cap?", "workspace_id": wid}).json()
    assert not qc["abstained"] and "310" in qc["answer"]


def test_deleting_primary_doc_restores_deduplicated_block_in_second_doc(tracked_env):
    client, _, _ = tracked_env
    shared = b"# Security\n\nAll production databases enforce AES-256 encryption at rest and TLS 1.3 in transit.\n"

    ws = client.post(
        "/workspaces/upload",
        data={"name": "Dedup Restore", "access_level": "public", "auto_tune": "false"},
        files=[
            ("files", ("primary.md", shared, "text/markdown")),
            ("files", ("secondary.md", shared, "text/markdown")),
        ],
    ).json()
    wid = ws["workspace_id"]
    # While both exist, duplicate in secondary.md is suppressed
    assert ws["cleaning"]["exact_duplicates_removed"] == 1
    assert ws["chunks"] == 1

    # Now delete primary.md -> secondary.md's copy MUST be automatically promoted, not lost!
    after = client.delete(f"/workspaces/{wid}/documents/primary.md").json()
    assert after["chunks"] == 1
    assert after["documents"][0]["name"] == "secondary.md"

    q = client.post("/query", json={"question": "What encryption standards do databases enforce?", "workspace_id": wid}).json()
    assert not q["abstained"]
    assert "AES-256" in q["answer"]
    assert q["quotes"][0]["source"] == "secondary.md"
