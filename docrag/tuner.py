"""Automatic per-corpus chunking auto-tuner ($0, deterministic).

When a user uploads documents, instead of guessing chunk_size=512:
1. Generates synthetic probe queries from the corpus's own sections, prose
   facts, and table rows (tracking each probe's ground-truth anchor text).
2. Evaluates candidate `(target_tokens, overlap_ratio)` configurations within
   the embedding model's hard token ceiling.
3. Measures Recall@5 and MRR on each candidate using HybridIndex.
4. Returns the winning chunks + a transparent TuningReport table.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from docrag.chunking import Chunk, chunk_document
from docrag.parsing import ParsedDocument
from docrag.retrieval import Embedder, HybridIndex

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_OR_CAP = re.compile(r"(?:\b[A-Z]{2,}\b|\b\d+(?:[.,]\d+)?%?\b)")


@dataclass
class CandidateResult:
    target_tokens: int
    overlap_ratio: float
    chunk_count: int
    avg_tokens: float
    max_tokens_seen: int
    recall_at_5: float
    mrr: float
    selected: bool = False

    def as_dict(self) -> dict:
        return {
            "target_tokens": self.target_tokens,
            "overlap_ratio": self.overlap_ratio,
            "chunk_count": self.chunk_count,
            "avg_tokens": round(self.avg_tokens, 1),
            "max_tokens_seen": self.max_tokens_seen,
            "recall_at_5": round(self.recall_at_5, 3),
            "mrr": round(self.mrr, 3),
            "selected": self.selected,
        }


@dataclass
class TuningReport:
    probes_generated: int = 0
    selected_target_tokens: int = 256
    selected_overlap_ratio: float = 0.12
    elapsed_ms: float = 0.0
    candidates: list[CandidateResult] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "probes_generated": self.probes_generated,
            "selected_target_tokens": self.selected_target_tokens,
            "selected_overlap_ratio": self.selected_overlap_ratio,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "candidates": [c.as_dict() for c in self.candidates],
        }


def _generate_synthetic_probes(
    docs: list[ParsedDocument],
    max_probes: int = 18,
) -> list[tuple[str, str]]:
    """Build (query, expected_substring) pairs from sections and salient facts."""
    probes: list[tuple[str, str]] = []
    for doc in docs:
        cur_heading = doc.title
        for b in doc.blocks:
            if b.kind == "heading":
                cur_heading = b.text
                continue
            if b.kind == "table":
                lines = [ln.strip() for ln in b.text.splitlines() if ln.strip()]
                if len(lines) >= 3:
                    headers = [c.strip() for c in lines[0].strip("|").split("|")]
                    cells = [c.strip() for c in lines[2].strip("|").split("|")]
                    if cells and cells[0]:
                        q = f"What are the {cur_heading} details for {cells[0]}?"
                        if len(headers) > 1 and len(cells) > 1 and cells[1]:
                            probes.append((q, cells[1]))
                        else:
                            probes.append((q, cells[0]))
            elif b.kind in ("paragraph", "list"):
                sents = [s.strip() for s in _SENT_RE.split(b.text) if len(s.split()) >= 6]
                # Prefer sentences containing concrete numbers/acronyms
                salient = [s for s in sents if _NUM_OR_CAP.search(s)] or sents[:1]
                if salient:
                    s = salient[0]
                    # Build a concise query from heading + key terms of sentence
                    words = [w.strip(".,:;()[]*") for w in s.split() if len(w.strip(".,:;()[]*")) > 3]
                    q_words = " ".join(words[:6])
                    q = f"{cur_heading}: {q_words}?"
                    anchor = " ".join(s.split()[:8])
                    probes.append((q, anchor))
            if len(probes) >= max_probes:
                return probes
    return probes


def auto_tune_chunking(
    docs: list[ParsedDocument],
    embedder: Embedder,
    access_levels: dict[str, str] | None = None,
    candidates: tuple[tuple[int, float], ...] = ((128, 0.12), (256, 0.12), (384, 0.12)),
    time_budget_s: float = 20.0,
) -> tuple[list[Chunk], TuningReport]:
    """Evaluate candidate chunk sizes on the uploaded corpus and return the winner."""
    t0 = time.perf_counter()
    access_levels = access_levels or {}
    hard_max = min(480, embedder.max_tokens - 16)
    probes = _generate_synthetic_probes(docs)

    def build_chunks(target: int, overlap: float) -> list[Chunk]:
        out: list[Chunk] = []
        for idx, d in enumerate(docs):
            out.extend(
                chunk_document(
                    d,
                    target_tokens=target,
                    overlap_ratio=overlap,
                    max_tokens=hard_max,
                    access_level=access_levels.get(d.name, "public"),
                    id_prefix=f"d{idx}",
                )
            )
        return out

    if not probes or len(docs) == 0:
        chunks = build_chunks(256, 0.12)
        return chunks, TuningReport(
            probes_generated=0,
            selected_target_tokens=256,
            selected_overlap_ratio=0.12,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    best_chunks: list[Chunk] = []
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    results: list[CandidateResult] = []
    chunks_by_idx: list[list[Chunk]] = []

    for target, overlap in candidates:
        if target > hard_max:
            continue
        if (time.perf_counter() - t0) > time_budget_s and results:
            break
        ch = build_chunks(target, overlap)
        if not ch:
            continue
        idx = HybridIndex(embedder=embedder, reranker=None)
        idx.add_chunks(ch)

        hits_at_5 = 0
        rr_sum = 0.0
        for q, anchor in probes:
            res, _ = idx.search(q, top_k=5, mode="hybrid", use_rerank=False, role="admin")
            rank_found = None
            a_low = anchor.lower()
            for r_i, p in enumerate(res, start=1):
                if a_low in p.text.lower():
                    rank_found = r_i
                    break
            if rank_found is not None:
                hits_at_5 += 1
                rr_sum += 1.0 / rank_found

        recall5 = hits_at_5 / len(probes)
        mrr = rr_sum / len(probes)
        avg_tok = sum(c.token_count for c in ch) / len(ch)
        max_tok = max(c.token_count for c in ch)

        cand_res = CandidateResult(
            target_tokens=target,
            overlap_ratio=overlap,
            chunk_count=len(ch),
            avg_tokens=avg_tok,
            max_tokens_seen=max_tok,
            recall_at_5=recall5,
            mrr=mrr,
        )
        results.append(cand_res)
        chunks_by_idx.append(ch)

        # Primary: Recall@5, Secondary: MRR, Tertiary: prefer balanced mid-size (~256)
        score_key = (round(recall5, 4), round(mrr, 4), -abs(target - 256))
        if score_key > best_key:
            best_key = score_key
            best_chunks = ch

    winner_idx = 0
    for i, ch in enumerate(chunks_by_idx):
        if ch is best_chunks:
            winner_idx = i
            results[i].selected = True
            break

    win = results[winner_idx]
    return best_chunks, TuningReport(
        probes_generated=len(probes),
        selected_target_tokens=win.target_tokens,
        selected_overlap_ratio=win.overlap_ratio,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        candidates=results,
    )
