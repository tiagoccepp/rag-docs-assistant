"""Configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- embeddings & reranking (local, $0) ---
    embedding_backend: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rerank_backend: Literal["cross-encoder", "lexical", "none"] = "cross-encoder"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- generation: "extractive" needs no key; "openai" = any OpenAI-compatible API ---
    llm_provider: Literal["extractive", "openai"] = "extractive"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_fallback_models: str = ""  # comma-separated, tried in order on 404/429/5xx
    llm_temperature: float = 0.0
    llm_max_tokens: int = 700
    llm_timeout_s: float = 45.0

    # --- chunking (token counts use the embedding model's own tokenizer) ---
    chunk_target_tokens: int = 256
    chunk_overlap_ratio: float = 0.12  # applied only when splitting inside prose
    min_chunk_tokens: int = 48
    auto_tune: bool = True
    tune_time_budget_s: float = 25.0

    # --- retrieval ---
    top_k_vector: int = 30
    top_k_bm25: int = 30
    top_k_rerank: int = 12
    top_k_final: int = 5
    rrf_k: int = 60

    # --- answer gates ---
    min_relevance: float = 0.05  # reranker probability of the best passage
    min_question_coverage: float = 0.5

    # --- service limits ---
    max_files: int = 10
    max_file_mb: float = 8.0
    max_workspace_mb: float = 25.0
    max_workspaces: int = 40
    workspace_ttl_minutes: int = 120
    rate_limit_per_min: int = 40


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
