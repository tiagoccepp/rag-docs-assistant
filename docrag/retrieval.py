"""Hybrid retrieval (dense vector + BM25 + RRF) with cross-encoder reranking and RBAC.

Every search enforces Role-Based Access Control (RBAC) *before* scoring and fusion,
so restricted documents can never enter the candidate pool or leak into LLM context.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from docrag.chunking import Chunk
from docrag.config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

ROLE_ACCESS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"public"}),
    "employee": frozenset({"public", "internal"}),
    "executive": frozenset({"public", "internal", "confidential"}),
    "admin": frozenset({"public", "internal", "confidential", "restricted"}),
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# --------------------------------------------------------------------------
# Embeddings (lazy process-wide model cache)
# --------------------------------------------------------------------------

_EMBED_CACHE: dict[str, object] = {}
_RERANK_CACHE: dict[str, object] = {}


class Embedder(ABC):
    name: str = "base"
    max_tokens: int = 512

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an L2-normalized float32 matrix of shape (len(texts), dim)."""

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([query])[0]


class HashEmbedder(Embedder):
    """Deterministic feature-hashing embedder (zero downloads, instant tests)."""

    name = "hash-384"
    max_tokens = 512

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            toks = _tokenize(txt)
            for tok in toks:
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if ((h >> 1) & 1) else -1.0
                mat[i, idx] += sign
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat


class FastEmbedder(Embedder):
    """Local ONNX neural embeddings via fastembed (BAAI/bge-small-en-v1.5, $0)."""

    max_tokens = 512

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.name = model_name
        self._model_name = model_name

    def _get(self):
        if self._model_name not in _EMBED_CACHE:
            from fastembed import TextEmbedding

            _EMBED_CACHE[self._model_name] = TextEmbedding(self._model_name)
        return _EMBED_CACHE[self._model_name]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = list(self._get().embed(list(texts)))
        mat = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms


# --------------------------------------------------------------------------
# Rerankers
# --------------------------------------------------------------------------

@dataclass
class RetrievedPassage:
    chunk_id: str
    text: str
    source: str
    section: str
    kind: str
    score: float  # final relevance score (0..1 when reranked)
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    page: int | None = None
    access_level: str = "public"
    also_in: list[str] = field(default_factory=list)


class Reranker(ABC):
    name: str = "none"

    @abstractmethod
    def score(self, query: str, passages: Sequence[RetrievedPassage]) -> list[float]:
        """Return relevance scores in [0, 1] aligned with `passages`."""


class CrossEncoderReranker(Reranker):
    """Local ONNX neural cross-encoder (Xenova/ms-marco-MiniLM-L-6-v2, $0)."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.name = model_name
        self._model_name = model_name

    def _get(self):
        if self._model_name not in _RERANK_CACHE:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            _RERANK_CACHE[self._model_name] = TextCrossEncoder(self._model_name)
        return _RERANK_CACHE[self._model_name]

    def score(self, query: str, passages: Sequence[RetrievedPassage]) -> list[float]:
        if not passages:
            return []
        logits = list(self._get().rerank(query, [p.text for p in passages]))
        return [round(_sigmoid(float(s)), 4) for s in logits]


class LexicalReranker(Reranker):
    """Fast deterministic token-overlap reranker for offline tests."""

    name = "lexical"

    def score(self, query: str, passages: Sequence[RetrievedPassage]) -> list[float]:
        q_terms = {t for t in _tokenize(query) if len(t) > 1}
        if not q_terms:
            return [0.0 for _ in passages]
        out: list[float] = []
        for p in passages:
            p_terms = set(_tokenize(p.text))
            overlap = len(q_terms & p_terms) / len(q_terms)
            # Combine lexical overlap with RRF rank signal
            bonus = min(0.25, p.rrf_score * 8.0)
            out.append(round(min(1.0, overlap * 0.8 + bonus), 4))
        return out


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "fastembed":
        try:
            return FastEmbedder(settings.embedding_model)
        except Exception as exc:
            logger.warning("FastEmbedder unavailable, falling back to HashEmbedder: %s", exc)
    return HashEmbedder()


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.rerank_backend == "none":
        return None
    if settings.rerank_backend == "cross-encoder":
        try:
            return CrossEncoderReranker(settings.rerank_model)
        except Exception as exc:
            logger.warning("CrossEncoder unavailable, falling back to LexicalReranker: %s", exc)
    return LexicalReranker()


# --------------------------------------------------------------------------
# BM25 + Reciprocal Rank Fusion
# --------------------------------------------------------------------------

class BM25Index:
    """BM25+ lexical index over tokenized chunks."""

    def __init__(self, tokenized: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.n = len(tokenized)
        self.k1 = k1
        self.b = b
        self.doc_lens = [len(d) for d in tokenized]
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        for doc in tokenized:
            counts: dict[str, int] = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query: str, allowed_indices: Sequence[int], top_k: int = 30) -> list[tuple[int, float]]:
        q_terms = _tokenize(query)
        if not q_terms or not allowed_indices:
            return []
        scored: list[tuple[int, float]] = []
        for idx in allowed_indices:
            tf_map = self.tf[idx]
            dl = self.doc_lens[idx]
            total = 0.0
            for t in q_terms:
                tf = tf_map.get(t, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
                total += self.idf(t) * (tf * (self.k1 + 1.0)) / denom
            if total > 0.0:
                scored.append((idx, total))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in ranked_lists:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


# --------------------------------------------------------------------------
# HybridIndex
# --------------------------------------------------------------------------

@dataclass
class RetrievalTrace:
    mode: str
    reranker: str
    role: str
    total_chunks: int
    eligible_chunks: int
    rbac_filtered: int
    embed_ms: float = 0.0
    bm25_ms: float = 0.0
    rerank_ms: float = 0.0

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "reranker": self.reranker,
            "role": self.role,
            "total_chunks": self.total_chunks,
            "eligible_chunks": self.eligible_chunks,
            "rbac_filtered": self.rbac_filtered,
            "embed_ms": round(self.embed_ms, 1),
            "bm25_ms": round(self.bm25_ms, 1),
            "rerank_ms": round(self.rerank_ms, 1),
        }


@dataclass
class SyncStats:
    chunks_before: int = 0
    chunks_after: int = 0
    vectors_reused: int = 0
    vectors_embedded: int = 0
    chunks_purged: int = 0

    def as_dict(self) -> dict:
        return {
            "chunks_before": self.chunks_before,
            "chunks_after": self.chunks_after,
            "vectors_reused": self.vectors_reused,
            "vectors_embedded": self.vectors_embedded,
            "chunks_purged": self.chunks_purged,
        }


class HybridIndex:
    """In-memory hybrid vector + BM25 index with pre-retrieval RBAC filtering."""

    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None
        self._bm25: BM25Index | None = None
        self._stem_df: dict[str, int] = {}

    @property
    def size(self) -> int:
        return len(self.chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        new_vecs = self.embedder.embed([c.text for c in chunks])
        self.chunks.extend(chunks)
        if self._matrix is None:
            self._matrix = new_vecs
        else:
            self._matrix = np.vstack([self._matrix, new_vecs])
        self._rebuild_lexical()

    def sync_chunks(self, desired_chunks: Sequence[Chunk]) -> SyncStats:
        """Incrementally reconcile index to `desired_chunks` via content-addressed delta sync.

        - Unchanged chunks reuse their existing embedding vector in O(1) (zero model calls).
        - Only new or modified chunk texts are sent to `self.embedder.embed()`.
        - Chunks from deleted or overwritten documents are evicted immediately from both
          the vector matrix and the BM25 index so stale text can never be retrieved.
        """
        chunks_before = len(self.chunks)
        existing_vecs: dict[str, np.ndarray] = {}
        old_keys: Counter[tuple[str, str]] = Counter()
        if self._matrix is not None:
            for i, c in enumerate(self.chunks):
                h = c.content_hash
                existing_vecs[h] = self._matrix[i]
                old_keys[(c.source, h)] += 1

        if not desired_chunks:
            self.chunks = []
            self._matrix = None
            self._bm25 = None
            self._stem_df = {}
            return SyncStats(
                chunks_before=chunks_before,
                chunks_after=0,
                vectors_reused=0,
                vectors_embedded=0,
                chunks_purged=chunks_before,
            )

        missing_hashes: list[str] = []
        missing_texts: list[str] = []
        seen_missing: set[str] = set()
        reused = 0

        for c in desired_chunks:
            h = c.content_hash
            if h in existing_vecs:
                reused += 1
            elif h not in seen_missing:
                seen_missing.add(h)
                missing_hashes.append(h)
                missing_texts.append(c.text)

        if missing_texts:
            computed = self.embedder.embed(missing_texts)
            for h, vec in zip(missing_hashes, computed, strict=False):
                existing_vecs[h] = vec

        rows = [existing_vecs[c.content_hash] for c in desired_chunks]
        self._matrix = np.vstack(rows).astype(np.float32, copy=False)
        self.chunks = list(desired_chunks)
        self._rebuild_lexical()

        new_keys: Counter[tuple[str, str]] = Counter((c.source, c.content_hash) for c in desired_chunks)
        purged = sum((old_keys - new_keys).values())

        return SyncStats(
            chunks_before=chunks_before,
            chunks_after=len(self.chunks),
            vectors_reused=reused,
            vectors_embedded=len(missing_texts),
            chunks_purged=purged,
        )

    def _rebuild_lexical(self) -> None:
        from docrag.grounding import stem

        tokenized = [_tokenize(c.text) for c in self.chunks]
        self._bm25 = BM25Index(tokenized)
        df: dict[str, int] = {}
        for toks in tokenized:
            for st in {stem(t) for t in toks}:
                df[st] = df.get(st, 0) + 1
        self._stem_df = df

    def term_weight(self, stemmed_term: str) -> float:
        """Corpus IDF of a stemmed term; smoothed with a floor of N>=8 for single-doc workspaces."""
        n = max(8, len(self.chunks))
        df = self._stem_df.get(stemmed_term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "dense", "bm25"] = "hybrid",
        use_rerank: bool = True,
        role: str = "employee",
        top_k_candidates: int = 24,
        top_k_rerank: int = 12,
    ) -> tuple[list[RetrievedPassage], RetrievalTrace]:
        allowed_levels = ROLE_ACCESS.get(role, ROLE_ACCESS["viewer"])
        eligible = [i for i, c in enumerate(self.chunks) if c.access_level in allowed_levels]
        trace = RetrievalTrace(
            mode=mode,
            reranker=self.reranker.name if (use_rerank and self.reranker) else "none",
            role=role,
            total_chunks=len(self.chunks),
            eligible_chunks=len(eligible),
            rbac_filtered=len(self.chunks) - len(eligible),
        )
        if not eligible or self._matrix is None or self._bm25 is None:
            return [], trace

        vec_ids: list[int] = []
        vec_scores: dict[int, float] = {}
        if mode in ("hybrid", "dense"):
            t0 = time.perf_counter()
            q_vec = self.embedder.embed_query(query)
            sub = self._matrix[eligible]
            sims = sub @ q_vec
            order = np.argsort(-sims)[:top_k_candidates]
            for pos in order:
                idx = eligible[int(pos)]
                vec_ids.append(idx)
                vec_scores[idx] = float(sims[int(pos)])
            trace.embed_ms = (time.perf_counter() - t0) * 1000.0

        bm25_ids: list[int] = []
        bm25_scores: dict[int, float] = {}
        if mode in ("hybrid", "bm25"):
            t0 = time.perf_counter()
            hits = self._bm25.search(query, eligible, top_k=top_k_candidates)
            for idx, sc in hits:
                bm25_ids.append(idx)
                bm25_scores[idx] = sc
            trace.bm25_ms = (time.perf_counter() - t0) * 1000.0

        vec_rank = {idx: r + 1 for r, idx in enumerate(vec_ids)}
        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_ids)}

        if mode == "hybrid":
            fused = reciprocal_rank_fusion([vec_ids, bm25_ids], k=self.rrf_k)
            ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)
        elif mode == "dense":
            ordered = [(idx, max(0.0, vec_scores[idx])) for idx in vec_ids]
        else:
            mx = max(bm25_scores.values(), default=1.0) or 1.0
            ordered = [(idx, bm25_scores[idx] / mx) for idx in bm25_ids]

        pool_limit = top_k_rerank if (use_rerank and self.reranker) else top_k
        candidates: list[RetrievedPassage] = []
        for idx, base_score in ordered[:pool_limit]:
            c = self.chunks[idx]
            candidates.append(
                RetrievedPassage(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    source=c.source,
                    section=c.section,
                    kind=c.kind,
                    score=round(float(base_score), 4),
                    vector_rank=vec_rank.get(idx),
                    bm25_rank=bm25_rank.get(idx),
                    rrf_score=round(float(base_score), 4) if mode == "hybrid" else 0.0,
                    page=c.page,
                    access_level=c.access_level,
                    also_in=list(c.also_in),
                )
            )

        if use_rerank and self.reranker and candidates:
            t0 = time.perf_counter()
            rr_scores = self.reranker.score(query, candidates)
            trace.rerank_ms = (time.perf_counter() - t0) * 1000.0
            for p, rs in zip(candidates, rr_scores, strict=False):
                p.rerank_score = rs
                p.score = rs
            candidates.sort(key=lambda p: p.score, reverse=True)

        return candidates[:top_k], trace
