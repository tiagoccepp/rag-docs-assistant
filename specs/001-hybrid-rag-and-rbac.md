# Spec 001: Hybrid Retrieval, Incremental Sync, and Pre-Retrieval RBAC

Status: accepted
Verification: `tests/test_ingestion.py`, `tests/test_incremental.py`, `tests/test_retrieval_rbac.py`, `tests/test_api.py`

## Problem

Naive fixed-window chunking breaks tables, full re-indexing wastes compute on unchanged files, and post-retrieval filtering risks leaking restricted documents through ranking signals.

## Requirements

- **AC-001.1** Parsers preserve headings, tables, lists, and code blocks across PDF, DOCX, HTML, CSV, Markdown, and plain text.
- **AC-001.2** Cleaning removes repeated headers/footers and tracks exact (SHA-256) and near-duplicate (5-shingle Jaccard) blocks.
- **AC-001.3** Incremental workspace sync reuses vectors for unchanged chunks in O(1) by content hash and removes deleted document vectors immediately.
- **AC-001.4** Role-based access (`viewer`, `employee`, `executive`, `admin`) filters candidate chunks before BM25/dense scoring and RRF fusion.
- **AC-001.5** `POST /workspaces/ingest-sample` runs the full ingestion pipeline (structure-aware parsing, deduplication, table preservation, and 128/256/384-token auto-tuning) over the bundled multi-format corpus (`PDF`, `DOCX`, `HTML`, `CSV`, `MD`) on demand.
