"""FastAPI service: multi-workspace auto-ingestion, hybrid retrieval, RBAC, and grounded answers."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path, PurePath
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from docrag.config import Settings, get_settings
from docrag.generate import build_llm, generate_answer
from docrag.parsing import SUPPORTED, UnsupportedFile
from docrag.retrieval import ROLE_ACCESS, build_embedder, build_reranker
from docrag.security import (
    SIMULATED_POISON_PAYLOAD,
    redact_pii,
    sanitize_passage_text,
    strip_redaction_placeholders,
)
from docrag.workspaces import DEFAULT_WORKSPACE_ID, WorkspaceManager

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

_manager: WorkspaceManager | None = None


def get_manager() -> WorkspaceManager:
    global _manager
    if _manager is None:
        s = get_settings()
        _manager = WorkspaceManager(
            settings=s,
            embedder=build_embedder(s),
            reranker=build_reranker(s),
        )
    return _manager


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-IP sliding-window rate limiter on write/query routes."""

    def __init__(self, app, prefixes: tuple[str, ...] = ("/query", "/workspaces")) -> None:
        super().__init__(app)
        self.prefixes = prefixes
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next):
        if request.method in ("POST", "PUT", "DELETE") and any(
            request.url.path.startswith(p) for p in self.prefixes
        ):
            limit = get_settings().rate_limit_per_min
            ip = request.client.host if request.client else "local"
            now = time.monotonic()
            q = self._hits[ip]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= limit:
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded ({limit} requests/min)."},
                )
            q.append(now)
        return await call_next(request)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    mgr = get_manager()
    if mgr.get(DEFAULT_WORKSPACE_ID) is None:
        corpus_dir = ROOT / "data" / "corpus"
        if corpus_dir.exists():
            ws = mgr.seed_default_corpus(corpus_dir, auto_tune=get_settings().auto_tune)
            if ws:
                print(
                    f"[startup] seeded '{ws.workspace_id}' "
                    f"({ws.index.size} chunks, tuned={ws.tuning_report.get('selected_target_tokens')}t)"
                )
    yield


app = FastAPI(
    title="VeriRAG — Production Hybrid-Search RAG",
    description=(
        "Hybrid retrieval (dense + BM25 + RRF) with cross-encoder reranking, "
        "pre-retrieval RBAC filtering, automatic document cleaning/dedup/chunk-tuning, "
        "and code-verified verbatim quotes."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(RateLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1500)
    workspace_id: str = Field(default=DEFAULT_WORKSPACE_ID, max_length=64)
    role: Literal["viewer", "employee", "executive", "admin"] = "employee"
    top_k: int = Field(default=5, ge=1, le=12)
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    use_rerank: bool = True
    simulate_indirect_injection: bool = False


class PassageOut(BaseModel):
    chunk_id: str
    text: str
    source: str
    section: str
    kind: str
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    page: int | None = None
    access_level: str = "public"
    also_in: list[str] = []
    sanitized: bool = False
    neutralized_patterns: list[str] = []


class QuoteOut(BaseModel):
    n: int
    statement: str
    quote: str
    start: int
    end: int
    source: str = ""
    section: str = ""
    page: int | None = None


class TraceOut(BaseModel):
    mode: str
    reranker: str
    role: str
    total_chunks: int
    eligible_chunks: int
    rbac_filtered: int
    embed_ms: float
    bm25_ms: float
    rerank_ms: float
    generate_ms: float
    verify_ms: float
    total_ms: float
    indirect_injection_neutralized: bool = False
    neutralized_patterns: list[str] = []
    pii_redacted: list[str] = []


class QueryResponse(BaseModel):
    answer: str
    citations: list[int]
    abstained: bool
    abstain_reason: str = ""
    model: str
    quotes: list[QuoteOut] = []
    unverified_claims_dropped: int = 0
    passages: list[PassageOut] = []
    trace: TraceOut


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
def serve_ui() -> FileResponse:
    ui_file = STATIC_DIR / "index.html"
    if not ui_file.exists():
        raise HTTPException(status_code=404, detail="UI bundle not found")
    return FileResponse(ui_file)


@app.get("/health")
def health() -> dict:
    s = get_settings()
    mgr = get_manager()
    ws = mgr.get(DEFAULT_WORKSPACE_ID)
    return {
        "status": "ok",
        "version": "2.0.0",
        "embedding_model": mgr.embedder.name,
        "rerank_model": mgr.reranker.name if mgr.reranker else "none",
        "llm_provider": s.llm_provider,
        "llm_model": s.llm_model if s.llm_provider == "openai" else "extractive-local",
        "default_workspace": DEFAULT_WORKSPACE_ID,
        "default_chunks": ws.index.size if ws else 0,
        "supported_formats": list(SUPPORTED),
        "roles": list(ROLE_ACCESS.keys()),
    }


@app.get("/metrics")
def metrics() -> dict:
    return get_manager().metrics.snapshot()


@app.get("/workspaces")
def list_workspaces() -> dict:
    return {"workspaces": get_manager().list_all()}


@app.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str) -> dict:
    ws = get_manager().get(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    return ws.summary()


async def _read_upload_payloads(
    files: list[UploadFile],
    access_level: str,
    s: Settings,
    existing_bytes: int = 0,
    existing_names: set[str] | None = None,
) -> list[tuple[str, bytes, str]]:
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one file.")
    max_file_bytes = int(s.max_file_mb * 1024 * 1024)
    max_total_bytes = int(s.max_workspace_mb * 1024 * 1024)
    names_after = set(existing_names or ())

    payloads: list[tuple[str, bytes, str]] = []
    total_bytes = existing_bytes
    for uf in files:
        fname = PurePath(uf.filename or "document.txt").name
        names_after.add(fname)
        if len(names_after) > s.max_files:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {s.max_files} documents per workspace.",
            )
        data = await uf.read()
        if len(data) > max_file_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"{fname} exceeds per-file limit ({s.max_file_mb:.0f} MB).",
            )
        total_bytes += len(data)
        if total_bytes > max_total_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Workspace exceeds size limit ({s.max_workspace_mb:.0f} MB).",
            )
        payloads.append((fname, data, access_level))
    return payloads


@app.post("/workspaces/upload")
async def upload_workspace(
    files: list[UploadFile] = File(...),
    name: str = Form(default="Custom Workspace"),
    access_level: Literal["public", "internal", "confidential", "restricted"] = Form(default="public"),
    auto_tune: bool = Form(default=True),
) -> dict:
    """Create a brand-new isolated workspace from one or more uploaded files."""
    s = get_settings()
    payloads = await _read_upload_payloads(files, access_level, s)
    try:
        ws = get_manager().ingest_files(
            payloads,
            name=name.strip() or "Custom Workspace",
            auto_tune=auto_tune,
        )
    except UnsupportedFile as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if ws.index.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the uploaded files.",
        )
    return ws.summary()


@app.post("/workspaces/{workspace_id}/documents")
async def upsert_workspace_documents(
    workspace_id: str,
    files: list[UploadFile] = File(...),
    access_level: Literal["public", "internal", "confidential", "restricted"] = Form(default="public"),
    re_tune: bool = Form(default=False),
) -> dict:
    """Incrementally add or update (overwrite) documents inside an existing workspace."""
    s = get_settings()
    mgr = get_manager()
    ws = mgr.get(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found.")

    incoming_names = {PurePath(uf.filename or "document.txt").name for uf in files}
    kept_bytes = sum(
        sd.size_bytes for name, sd in ws.raw_docs.items() if name not in incoming_names
    )
    payloads = await _read_upload_payloads(
        files,
        access_level,
        s,
        existing_bytes=kept_bytes,
        existing_names=set(ws.raw_docs.keys()),
    )
    try:
        ws = mgr.upsert_documents(workspace_id, payloads, re_tune=re_tune)
    except UnsupportedFile as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ws.summary()


@app.delete("/workspaces/{workspace_id}/documents/{doc_name}")
def delete_workspace_document(workspace_id: str, doc_name: str) -> dict:
    """Remove a document from `workspace_id` and immediately evict its stale chunks/vectors."""
    mgr = get_manager()
    try:
        ws = mgr.delete_document(workspace_id, doc_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ws.summary()


@app.post("/workspaces/reset-default")
def reset_default_workspace() -> dict:
    """Restore the pre-seeded enterprise demo workspace to its initial 5 documents."""
    corpus_dir = ROOT / "data" / "corpus"
    ws = get_manager().seed_default_corpus(corpus_dir, auto_tune=get_settings().auto_tune)
    if ws is None:
        raise HTTPException(status_code=500, detail="Default corpus directory missing.")
    return ws.summary()


@app.post("/workspaces/ingest-sample")
def ingest_sample_bundle() -> dict:
    """Run full parsing, cleaning, dedup and chunk auto-tuning over the bundled multi-format set."""
    sample_dir = ROOT / "data" / "synthetic_helios"
    if not sample_dir.exists():
        raise HTTPException(status_code=500, detail="Sample multi-format corpus directory missing.")
    payloads: list[tuple[str, bytes, str]] = []
    for path in sorted(sample_dir.iterdir()):
        if not path.is_file():
            continue
        level = "confidential" if "board" in path.name.lower() else "public"
        payloads.append((path.name, path.read_bytes(), level))
    if not payloads:
        raise HTTPException(status_code=500, detail="No sample documents found.")
    ws = get_manager().ingest_files(
        payloads,
        name="Helios Payments (PDF + DOCX + HTML + CSV)",
        auto_tune=True,
    )
    return ws.summary()


@app.post("/query", response_model=QueryResponse)
def query_workspace(req: QueryRequest) -> QueryResponse:
    t_total = time.perf_counter()
    s = get_settings()
    mgr = get_manager()
    ws = mgr.get(req.workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{req.workspace_id}' not found.")

    q_redacted = redact_pii(req.question)
    pii_types: list[str] = list(q_redacted.detected_types)
    search_query = strip_redaction_placeholders(q_redacted.redacted_text) or req.question

    passages, r_trace = ws.index.search(
        search_query,
        top_k=req.top_k,
        mode=req.retrieval_mode,
        use_rerank=req.use_rerank,
        role=req.role,
        top_k_candidates=s.top_k_vector,
        top_k_rerank=s.top_k_rerank,
    )

    sanitized_passages = []
    passage_meta: list[tuple[bool, list[str]]] = []
    all_neutralized: list[str] = []
    for idx, p in enumerate(passages):
        raw_text = p.text
        if req.simulate_indirect_injection and idx == 0:
            raw_text = raw_text + SIMULATED_POISON_PAYLOAD
        san = sanitize_passage_text(raw_text)
        p_pii = redact_pii(san.clean_text)
        for ptype in p_pii.detected_types:
            if ptype not in pii_types:
                pii_types.append(ptype)
        for pat in san.neutralized_patterns:
            if pat not in all_neutralized:
                all_neutralized.append(pat)
        sanitized_passages.append(replace(p, text=san.clean_text))
        passage_meta.append((san.sanitized, san.neutralized_patterns))

    llm = build_llm(s)
    gen = generate_answer(
        search_query,
        sanitized_passages,
        settings=s,
        llm=llm,
        term_weight=ws.index.term_weight,
    )

    total_ms = (time.perf_counter() - t_total) * 1000.0
    mgr.metrics.record(
        total_ms=total_ms,
        abstained=gen.abstained,
        quotes_verified=len(gen.quotes),
        claims_dropped=len(gen.rejected),
        rbac_filtered=r_trace.rbac_filtered,
    )

    trace = TraceOut(
        **r_trace.as_dict(),
        generate_ms=gen.generate_ms,
        verify_ms=gen.verify_ms,
        total_ms=round(total_ms, 1),
        indirect_injection_neutralized=bool(all_neutralized),
        neutralized_patterns=all_neutralized,
        pii_redacted=pii_types,
    )

    return QueryResponse(
        answer=gen.answer,
        citations=gen.citations,
        abstained=gen.abstained,
        abstain_reason=gen.abstain_reason,
        model=gen.model,
        quotes=[QuoteOut(**q) for q in gen.quotes],
        unverified_claims_dropped=len(gen.rejected),
        passages=[
            PassageOut(
                chunk_id=p.chunk_id,
                text=p.text,
                source=p.source,
                section=p.section,
                kind=p.kind,
                score=p.score,
                vector_rank=p.vector_rank,
                bm25_rank=p.bm25_rank,
                rrf_score=p.rrf_score,
                rerank_score=p.rerank_score,
                page=p.page,
                access_level=p.access_level,
                also_in=p.also_in,
                sanitized=meta[0],
                neutralized_patterns=meta[1],
            )
            for p, meta in zip(sanitized_passages, passage_meta, strict=True)
        ],
        trace=trace,
    )
