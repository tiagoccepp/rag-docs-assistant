"""Tests for hybrid retrieval (dense + BM25 + RRF), reranking, and RBAC enforcement."""

from docrag.chunking import chunk_document
from docrag.parsing import parse_file
from docrag.retrieval import HashEmbedder, HybridIndex, LexicalReranker


def _build_index() -> HybridIndex:
    pub = parse_file(
        "handbook.md",
        b"# Handbook\n\n## Time Off\n\nEmployees receive 20 vacation days per year.\n",
    )
    internal = parse_file(
        "runbook.md",
        b"# Runbook\n\n## Errors\n\nERR-AUTH-401 requires running bin/refresh-jwks --force immediately.\n",
    )
    conf = parse_file(
        "exec.md",
        b"# Executive Comp\n\n## CEO\n\nThe CEO base salary is USD 450,000 per year.\n",
    )
    idx = HybridIndex(embedder=HashEmbedder(dim=128), reranker=LexicalReranker())
    idx.add_chunks(chunk_document(pub, access_level="public", id_prefix="p"))
    idx.add_chunks(chunk_document(internal, access_level="internal", id_prefix="i"))
    idx.add_chunks(chunk_document(conf, access_level="confidential", id_prefix="c"))
    return idx


def test_hybrid_search_finds_exact_error_code():
    idx = _build_index()
    res, trace = idx.search("How to fix ERR-AUTH-401?", top_k=3, mode="hybrid", role="employee")
    assert res and res[0].source == "runbook.md"
    assert res[0].bm25_rank == 1
    assert trace.mode == "hybrid"


def test_rbac_blocks_confidential_docs_for_employee_and_viewer():
    idx = _build_index()
    # Employee cannot retrieve confidential executive compensation
    res_emp, tr_emp = idx.search("CEO base salary USD 450000", top_k=5, role="employee")
    assert all(p.access_level != "confidential" for p in res_emp)
    assert tr_emp.rbac_filtered == 1

    # Viewer cannot retrieve internal or confidential
    res_view, tr_view = idx.search("ERR-AUTH-401", top_k=5, role="viewer")
    assert all(p.access_level == "public" for p in res_view)
    assert tr_view.rbac_filtered == 2

    # Executive CAN retrieve confidential
    res_exec, tr_exec = idx.search("What is the CEO base salary?", top_k=5, role="executive")
    assert any(p.source == "exec.md" for p in res_exec)
    assert tr_exec.rbac_filtered == 0


def test_retrieval_modes_all_work():
    idx = _build_index()
    for mode in ("hybrid", "dense", "bm25"):
        res, trace = idx.search("vacation days", top_k=2, mode=mode, use_rerank=False, role="employee")
        assert res and trace.mode == mode
        assert res[0].source == "handbook.md"
