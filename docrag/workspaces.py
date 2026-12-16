"""Workspace manager, incremental content-addressed document sync, and runtime metrics."""

from __future__ import annotations

import copy
import hashlib
import math
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from docrag.chunking import chunk_document
from docrag.cleaning import clean_and_deduplicate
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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clone_parsed(doc: ParsedDocument) -> ParsedDocument:
    """Deep-copy a ParsedDocument so `also_in` mutations during dedup stay pure."""
    return copy.deepcopy(doc)


@dataclass
class StoredDocument:
    name: str
    parsed: ParsedDocument
    file_hash: str
    access_level: str
    size_bytes: int
    updated_at: float = field(default_factory=time.time)


@dataclass
class Workspace:
    workspace_id: str
    name: str
    index: HybridIndex
    raw_docs: dict[str, StoredDocument] = field(default_factory=dict)
    target_tokens: int = 256
    overlap_ratio: float = 0.12
    documents: list[dict] = field(default_factory=list)
    cleaning_report: dict = field(default_factory=dict)
    tuning_report: dict = field(default_factory=dict)
    last_mutation: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    is_default: bool = False

    def summary(self) -> dict:
        return {
            "workspace_id": self.workspace_id,
            "name": self.name,
            "chunks": self.index.size,
            "target_tokens": self.target_tokens,
            "overlap_ratio": self.overlap_ratio,
            "documents": self.documents,
            "cleaning": self.cleaning_report,
            "tuning": self.tuning_report,
            "last_mutation": self.last_mutation,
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

    def _rebuild_doc_metadata(self, ws: Workspace, cleaned: list[ParsedDocument]) -> list[dict]:
        chunks_per_doc = Counter(c.source for c in ws.index.chunks)
        cleaned_by_name = {d.name: d for d in cleaned}
        meta: list[dict] = []
        for name, sd in ws.raw_docs.items():
            cd = cleaned_by_name.get(name)
            meta.append(
                {
                    "name": name,
                    "access_level": sd.access_level,
                    "version": sd.file_hash[:10],
                    "size_bytes": sd.size_bytes,
                    "blocks": len(cd.blocks) if cd else 0,
                    "chunks": chunks_per_doc.get(name, 0),
                    "pages": sd.parsed.pages,
                    "notes": sd.parsed.notes,
                }
            )
        return meta

    def _reconcile_workspace(self, ws: Workspace, run_tune: bool = False) -> dict:
        """Clean, deduplicate, chunk, and delta-sync vectors for `ws.raw_docs`."""
        if not ws.raw_docs:
            stats = ws.index.sync_chunks([])
            ws.cleaning_report = {
                "documents_in": 0,
                "blocks_in": 0,
                "boilerplate_removed": 0,
                "exact_duplicates_removed": 0,
                "near_duplicates_removed": 0,
                "blocks_out": 0,
                "tables_preserved": 0,
                "lists_preserved": 0,
                "duplicates": [],
            }
            ws.documents = []
            return stats.as_dict()

        parsed_copies = [_clone_parsed(sd.parsed) for sd in ws.raw_docs.values()]
        access_map = {name: sd.access_level for name, sd in ws.raw_docs.items()}
        cleaned, clean_rep = clean_and_deduplicate(parsed_copies)

        if run_tune:
            desired_chunks, tune_rep = auto_tune_chunking(
                cleaned,
                embedder=self.embedder,
                access_levels=access_map,
                time_budget_s=self.settings.tune_time_budget_s,
            )
            ws.target_tokens = tune_rep.selected_target_tokens
            ws.overlap_ratio = tune_rep.selected_overlap_ratio
            ws.tuning_report = tune_rep.as_dict()
        else:
            hard_max = min(480, self.embedder.max_tokens - 16)
            desired_chunks = []
            for idx, d in enumerate(cleaned):
                desired_chunks.extend(
                    chunk_document(
                        d,
                        target_tokens=ws.target_tokens,
                        overlap_ratio=ws.overlap_ratio,
                        max_tokens=hard_max,
                        access_level=access_map.get(d.name, "public"),
                        id_prefix=f"d{idx}",
                    )
                )
            if not ws.tuning_report:
                ws.tuning_report = TuningReport(
                    probes_generated=0,
                    selected_target_tokens=ws.target_tokens,
                    selected_overlap_ratio=ws.overlap_ratio,
                ).as_dict()

        stats = ws.index.sync_chunks(desired_chunks)
        ws.cleaning_report = clean_rep.as_dict()
        ws.documents = self._rebuild_doc_metadata(ws, cleaned)
        return stats.as_dict()

    def ingest_files(
        self,
        files: Sequence[tuple[str, bytes, str]],  # (filename, raw_bytes, access_level)
        name: str = "Uploaded Workspace",
        workspace_id: str | None = None,
        auto_tune: bool | None = None,
        is_default: bool = False,
    ) -> Workspace:
        """Create a fresh workspace from an initial batch of files."""
        t0 = time.perf_counter()
        self._evict_stale()
        wid = workspace_id or f"ws-{uuid.uuid4().hex[:8]}"
        index = HybridIndex(embedder=self.embedder, reranker=self.reranker, rrf_k=self.settings.rrf_k)
        ws = Workspace(
            workspace_id=wid,
            name=name,
            index=index,
            target_tokens=self.settings.chunk_target_tokens,
            overlap_ratio=self.settings.chunk_overlap_ratio,
            is_default=is_default,
        )

        added: list[str] = []
        for fname, data, level in files:
            doc = parse_file(fname, data)
            ws.raw_docs[doc.name] = StoredDocument(
                name=doc.name,
                parsed=doc,
                file_hash=_sha256_bytes(data),
                access_level=level,
                size_bytes=len(data),
            )
            added.append(doc.name)

        run_tune = self.settings.auto_tune if auto_tune is None else auto_tune
        sync_dict = self._reconcile_workspace(ws, run_tune=run_tune)
        ws.last_mutation = {
            "op": "create",
            "docs_added": added,
            "docs_updated": [],
            "docs_unchanged": [],
            "docs_deleted": [],
            **sync_dict,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        self._workspaces[wid] = ws
        return ws

    def upsert_documents(
        self,
        workspace_id: str,
        files: Sequence[tuple[str, bytes, str]],
        re_tune: bool = False,
    ) -> Workspace:
        """Incrementally add new documents or overwrite changed documents in `workspace_id`.

        - Identical files (same filename + SHA-256 + access_level) are skipped in O(1).
        - Updated files overwrite their previous version and purge obsolete chunks.
        - Unchanged chunks across existing and edited files reuse their vectors without
          calling the neural embedding model.
        """
        t0 = time.perf_counter()
        ws = self.get(workspace_id)
        if ws is None:
            raise KeyError(f"Workspace '{workspace_id}' not found.")

        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []

        for fname, data, level in files:
            clean_name = PurePath(fname).name
            fhash = _sha256_bytes(data)
            prev = ws.raw_docs.get(clean_name)
            if prev is not None and prev.file_hash == fhash and prev.access_level == level:
                unchanged.append(clean_name)
                continue
            doc = parse_file(fname, data)
            if prev is None:
                added.append(doc.name)
            else:
                updated.append(doc.name)
            ws.raw_docs[doc.name] = StoredDocument(
                name=doc.name,
                parsed=doc,
                file_hash=fhash,
                access_level=level,
                size_bytes=len(data),
            )

        if not added and not updated and not re_tune:
            ws.last_mutation = {
                "op": "upsert",
                "docs_added": [],
                "docs_updated": [],
                "docs_unchanged": unchanged,
                "docs_deleted": [],
                "chunks_before": ws.index.size,
                "chunks_after": ws.index.size,
                "vectors_reused": ws.index.size,
                "vectors_embedded": 0,
                "chunks_purged": 0,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            return ws

        # Keep existing chunk size for incremental adds unless workspace was empty or re_tune=True
        should_tune = re_tune or (ws.index.size == 0 and self.settings.auto_tune)
        sync_dict = self._reconcile_workspace(ws, run_tune=should_tune)
        ws.last_mutation = {
            "op": "upsert",
            "docs_added": added,
            "docs_updated": updated,
            "docs_unchanged": unchanged,
            "docs_deleted": [],
            **sync_dict,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return ws

    def delete_document(self, workspace_id: str, doc_name: str) -> Workspace:
        """Delete `doc_name` from `workspace_id`, purging its vectors and restoring any deduplicated blocks."""
        t0 = time.perf_counter()
        ws = self.get(workspace_id)
        if ws is None:
            raise KeyError(f"Workspace '{workspace_id}' not found.")
        clean_name = PurePath(doc_name).name
        if clean_name not in ws.raw_docs:
            raise FileNotFoundError(f"Document '{clean_name}' not found in workspace '{workspace_id}'.")

        del ws.raw_docs[clean_name]
        sync_dict = self._reconcile_workspace(ws, run_tune=False)
        ws.last_mutation = {
            "op": "delete",
            "docs_added": [],
            "docs_updated": [],
            "docs_unchanged": [],
            "docs_deleted": [clean_name],
            **sync_dict,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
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
