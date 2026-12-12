"""Workspace manager, end-to-end ingestion pipeline, and runtime metrics."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from docrag.chunking import Chunk, chunk_document
from docrag.cleaning import CleaningReport, clean_and_deduplicate
from docrag.config import Settings
from docrag.parsing import ParsedDocument, parse_file
from docrag.retrieval import Embedder, HybridIndex, Reranker
from docrag.tuner import TuningReport, auto_tune_chunking

DEFAULT_WORKSPACE_ID = "meridian-demo"

CORPUS_ACCESS: dict[str, str] = {
    "01-employee-handbook.md": "public",
    "02-product-sla-pricing.md": "public",
    "03-expense-travel-policy.md": "internal",
    "04-oncall-runbook.md": "internal",
    "05-executive-compensation.md": "confidential",
}


@dataclass
class Workspace:
    workspace_id: str
    name: str
    index: HybridIndex
    documents: list[dict] = field(default_factory=list)
    cleaning_report: dict = field(default_factory=dict)
    tuning_report: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    is_default: bool = False

    def summary(self) -> dict:
        return {
            "workspace_id": self.workspace_id,
            "name": self.name,
            "chunks": self.index.size,
            "documents": self.documents,
            "cleaning": self.cleaning_report,
            "tuning": self.tuning_report,
            "is_default": self.is_default,
        }


@dataclass
class MetricsTracker:
    queries_total: int = 0
    abstained_total: int = 0
    quotes_verified_total: int = 0
    claims_dropped_total: int = 0
    rbac_filtered_queries: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def record(
        self,
        total_ms: float,
        abstained: bool,
        quotes_verified: int,
        claims_dropped: int,
        rbac_filtered: int,
    ) -> None:
        self.queries_total += 1
        if abstained:
            self.abstained_total += 1
        self.quotes_verified_total += quotes_verified
        self.claims_dropped_total += claims_dropped
        if rbac_filtered > 0:
            self.rbac_filtered_queries += 1
        self.latencies_ms.append(total_ms)
        if len(self.latencies_ms) > 500:
            self.latencies_ms = self.latencies_ms[-500:]

    def snapshot(self) -> dict:
        lats = sorted(self.latencies_ms)
        avg = sum(lats) / len(lats) if lats else 0.0
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(math.ceil(len(lats) * 0.95)) - 1)] if lats else 0.0
        return {
            "queries_total": self.queries_total,
            "abstained_total": self.abstained_total,
            "abstention_rate": round(self.abstained_total / max(1, self.queries_total), 3),
            "quotes_verified_total": self.quotes_verified_total,
            "claims_dropped_total": self.claims_dropped_total,
            "rbac_filtered_queries": self.rbac_filtered_queries,
            "latency_ms": {
                "avg": round(avg, 1),
                "p50": round(p50, 1),
                "p95": round(p95, 1),
            },
        }


class WorkspaceManager:
    def __init__(self, settings: Settings, embedder: Embedder, reranker: Reranker | None) -> None:
        self.settings = settings
        self.embedder = embedder
        self.reranker = reranker
        self._workspaces: dict[str, Workspace] = {}
        self.metrics = MetricsTracker()

    def _evict_stale(self) -> None:
        now = time.time()
        ttl = self.settings.workspace_ttl_minutes * 60
        stale = [
            wid
            for wid, ws in self._workspaces.items()
            if not ws.is_default and (now - ws.last_used_at) > ttl
        ]
        for wid in stale:
            self._workspaces.pop(wid, None)
        while len(self._workspaces) > self.settings.max_workspaces:
            candidates = [ws for ws in self._workspaces.values() if not ws.is_default]
            if not candidates:
                break
            oldest = min(candidates, key=lambda w: w.last_used_at)
            self._workspaces.pop(oldest.workspace_id, None)

    def ingest_files(
        self,
        files: Sequence[tuple[str, bytes, str]],  # (filename, raw_bytes, access_level)
        name: str = "Uploaded Workspace",
        workspace_id: str | None = None,
        auto_tune: bool | None = None,
        is_default: bool = False,
    ) -> Workspace:
        self._evict_stale()
        parsed: list[ParsedDocument] = []
        access_map: dict[str, str] = {}
        for fname, data, level in files:
            doc = parse_file(fname, data)
            parsed.append(doc)
            access_map[doc.name] = level

        cleaned, clean_rep = clean_and_deduplicate(parsed)

        run_tune = self.settings.auto_tune if auto_tune is None else auto_tune
        if run_tune:
            chunks, tune_rep = auto_tune_chunking(
                cleaned,
                embedder=self.embedder,
                access_levels=access_map,
                time_budget_s=self.settings.tune_time_budget_s,
            )
        else:
            hard_max = min(480, self.embedder.max_tokens - 16)
            chunks = []
            for idx, d in enumerate(cleaned):
                chunks.extend(
                    chunk_document(
                        d,
                        target_tokens=self.settings.chunk_target_tokens,
                        overlap_ratio=self.settings.chunk_overlap_ratio,
                        max_tokens=hard_max,
                        access_level=access_map.get(d.name, "public"),
                        id_prefix=f"d{idx}",
                    )
                )
            tune_rep = TuningReport(
                probes_generated=0,
                selected_target_tokens=self.settings.chunk_target_tokens,
                selected_overlap_ratio=self.settings.chunk_overlap_ratio,
            )

        index = HybridIndex(embedder=self.embedder, reranker=self.reranker, rrf_k=self.settings.rrf_k)
        index.add_chunks(chunks)

        wid = workspace_id or f"ws-{uuid.uuid4().hex[:8]}"
        doc_meta = [
            {
                "name": d.name,
                "access_level": access_map.get(d.name, "public"),
                "blocks": len(d.blocks),
                "pages": d.pages,
                "notes": d.notes,
            }
            for d in cleaned
        ]
        ws = Workspace(
            workspace_id=wid,
            name=name,
            index=index,
            documents=doc_meta,
            cleaning_report=clean_rep.as_dict(),
            tuning_report=tune_rep.as_dict(),
            is_default=is_default,
        )
        self._workspaces[wid] = ws
        return ws

    def seed_default_corpus(self, corpus_dir: Path, auto_tune: bool = True) -> Workspace | None:
        if not corpus_dir.exists():
            return None
        files: list[tuple[str, bytes, str]] = []
        for p in sorted(corpus_dir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                level = CORPUS_ACCESS.get(p.name, "public")
                files.append((p.name, p.read_bytes(), level))
        if not files:
            return None
        return self.ingest_files(
            files,
            name="Meridian Cloud Enterprise Docs",
            workspace_id=DEFAULT_WORKSPACE_ID,
            auto_tune=auto_tune,
            is_default=True,
        )

    def get(self, workspace_id: str) -> Workspace | None:
        ws = self._workspaces.get(workspace_id)
        if ws is not None:
            ws.last_used_at = time.time()
        return ws

    def list_all(self) -> list[dict]:
        self._evict_stale()
        return [ws.summary() for ws in self._workspaces.values()]
