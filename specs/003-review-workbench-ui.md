# Spec 003: Grounded RAG Review Workbench UI

Status: accepted
Verification: `tests/test_api.py`, manual browser audit at `1440px` and `390px`

## Problem

Reviewers need to judge retrieval quality, RBAC enforcement, and verbatim quote grounding in seconds without inspecting raw JSON logs.

## Requirements

- **AC-003.1** The header exposes the RBAC role selector, document manager trigger, and a direct link to the GitHub repository without displaying raw internal model strings.
- **AC-003.2** The empty state summarizes verified benchmark guarantees and provides 1-click scenarios covering table extraction, exact error codes, unanswerable abstention, and RBAC access control.
- **AC-003.3** Every answer renders a verification verdict (`Verified` vs `Abstained`), clickable inline citations that highlight exact `(start, end)` character offsets in the evidence rail, and a proportional stage-latency bar (`embed`, `bm25`, `rerank`, `verify`, `total`).
- **AC-003.4** When a query abstains while `rbac_filtered > 0` under a lower privilege role, the UI offers a 1-click `"Switch to Executive & re-run"` action so reviewers can verify pre-retrieval RBAC live.
- **AC-003.5** Layout fits desktop (`1440px`) and mobile (`390px`) with zero horizontal scroll, `>= 4.5:1` contrast, `>= 44px` touch targets on mobile, and `prefers-reduced-motion` support.
- **AC-003.6** The workbench exposes a 1-click "Simulate poisoned doc" toggle and surfaces sanitizer verdicts (`Indirect injection neutralized` / `Sanitizer OK`) and `PII redacted` badges inline in both the answer card and the evidence rail.
- **AC-003.7** The initial screen opens in a focused single-column ingestion view (drag-and-drop PDF/DOCX/MD/CSV/HTML/TXT dropzone + 1-click "Try sample bundle (PDF + DOCX + HTML + CSV)" + 1-click "Open Meridian Enterprise Docs").
- **AC-003.8** Once documents are ingested or a sample workspace is selected, the UI transitions automatically into the 2-column Chat + Retrieved Evidence workspace with corpus-appropriate default questions, free-form chat input, a compact ingestion summary banner, and a "Change docs" button to return to upload.
