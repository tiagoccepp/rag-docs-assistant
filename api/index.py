"""Vercel serverless ASGI entrypoint for VeriRAG."""

from __future__ import annotations

import os

# Keep serverless cold starts fast and within Vercel's 250 MB function limit.
os.environ.setdefault("EMBEDDING_BACKEND", "hash")
os.environ.setdefault("RERANK_BACKEND", "lexical")
os.environ.setdefault("LLM_PROVIDER", "extractive")

from docrag.api import app  # noqa: E402

__all__ = ["app"]
