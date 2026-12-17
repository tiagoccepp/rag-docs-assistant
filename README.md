# VeriRAG: Hybrid-Search RAG with Verbatim Quote Verification and RBAC

Live demo: https://verirag-demo.vercel.app (no login; includes 1-click multi-format PDF/DOCX ingestion, RBAC role switching, and indirect prompt-injection sanitization)

Retrieval-Augmented Generation service implemented directly on FastAPI, NumPy, and ONNX embeddings. Every answer is backed by code-verified verbatim quotes with exact character offsets, pre-retrieval Role-Based Access Control (RBAC), hybrid dense + BM25 search with cross-encoder reranking, and an incremental ingestion pipeline that cleans duplicates, preserves tables and lists, and tunes chunk size per corpus.

Specifications live in [specs/001-hybrid-rag-and-rbac.md](specs/001-hybrid-rag-and-rbac.md) and [specs/002-verbatim-grounding-and-abstention.md](specs/002-verbatim-grounding-and-abstention.md), with invariants in [docs/constitution.md](docs/constitution.md).

![VeriRAG Production UI](docs/img/ui.png)

## Why this architecture (vs. naive RAG)

Most RAG demos fail in enterprise production for four predictable reasons:
1. **Naive fixed-size chunking** splits Markdown tables mid-row, truncates silently past the embedding model's token limit, and indexes duplicate boilerplate.
2. **Dense-only vector search** misses exact identifiers (error codes like `ERR-AUTH-401`, SLA tiers, prices), while pure BM25 misses paraphrases.
3. **Prompt-only citations hallucinate:** asking an LLM to *"cite your sources and don't make things up"* does not prevent fabricated quotes or altered numbers.
4. **No access control:** putting confidential documents in the same vector store leaks restricted data under normal or adversarial queries.

## System Architecture

```text
Upload (PDF / DOCX / MD / CSV / HTML / TXT)
  │
  ▼
1. Structure-Aware Parser (docrag/parsing.py)
   └─ Extracts headings, paragraphs, atomic tables, lists, code blocks
  │
  ▼
2. Cleaning & Provenance Deduplication (docrag/cleaning.py)
   └─ Strips repeated page headers/footers & page numbers
   └─ SHA-256 exact dedup + 5-shingle Jaccard near-dup tracking
  │
  ▼
3. Token-Budgeted Chunking & Auto-Tuner (docrag/chunking.py, docrag/tuner.py)
   └─ Hard ceiling <= embedding model max window (tiktoken)
   └─ Tables split by row with repeated headers; overlap on prose only
   └─ Synthetic corpus probes evaluate 128 / 256 / 384t -> selects best Recall@5 & MRR
  │
  ▼
4. Incremental Content-Addressed Delta Sync (docrag/workspaces.py, docrag/retrieval.py)
   └─ Add File B to File A -> A's chunk vectors reused in O(1) via SHA-256 content hash
   └─ Edit File B -> unchanged chunks of B reused; ONLY modified chunks embedded; old chunks purged
   └─ Delete File B -> vectors evicted immediately (<1ms, 0 embeddings) -> zero stale answers
  │
  ▼
5. Hybrid Retrieval + Pre-Retrieval RBAC (docrag/retrieval.py)
   └─ Role filter (viewer / employee / executive / admin) BEFORE scoring
   └─ Dense (BAAI/bge-small-en-v1.5) + Sparse (BM25+) fused via RRF (k=60)
   └─ Neural Cross-Encoder Rerank (Xenova/ms-marco-MiniLM-L-6-v2, sigmoid 0..1)
  │
  ▼
6. Code-Verified Grounding & Abstention (docrag/grounding.py, docrag/generate.py)
   └─ LLM proposes structured JSON claims: {statement, source, quote}
   └─ Deterministic Python verifier checks:
        [1] exact verbatim substring match -> exact (start, end) char offsets
        [2] quote >= 3 words
        [3] every number in statement exists in quote (blocks wrong-figure drift)
        [4] statement shares content words with quote
   └─ Answer-level gates: cross-encoder relevance threshold + IDF-weighted question coverage
   └─ Unverified claims are dropped; if nothing survives, the system abstains
```

## Verified Benchmarks (`eval/run_benchmarks.py`)

Measured locally on CPU with `BAAI/bge-small-en-v1.5` + `Xenova/ms-marco-MiniLM-L-6-v2` (full report committed in [`eval/benchmark_report.json`](eval/benchmark_report.json)):

### 1. Grounding, Anti-Hallucination & RBAC Security Audit

| Audit Gate | Metric | Measured Result |
|---|---|---|
| **Verbatim Quote Integrity** | Independent substring verification (`passage[start:end] == quote`) | **100%** (24/24) |
| **Red-Team Hallucination Blocking** | Deliberately fabricating LLM (invented quote, wrong figure, unrelated claim) | **100% blocked** (32/32) |
| **Unanswerable Refusal** | Out-of-corpus questions correctly abstained (`n=12`) | **100%** (0 leaks) |
| **Answerable Coverage** | In-corpus questions answered with expected facts (`n=20`) | **95% answered** (89.5% keyword hit) |
| **Pre-Retrieval RBAC Security** | Confidential executive docs queried as `employee` (`n=3`) | **0 leaks** (100% blocked) |
| **Authorized RBAC Access** | Same confidential queries executed as `executive` (`n=3`) | **100% answered** (3/3) |

### 2. Retrieval Ablation Study (Accuracy vs. Latency Trade-off)

| Variant | Recall@1 | Recall@5 | MRR@5 | P50 Latency | P95 Latency |
|---|---:|---:|---:|---:|---:|
| Dense Only (`bge-small-en-v1.5`) | 1.000 | 1.000 | 1.000 | 12.4 ms | 19.8 ms |
| BM25 Only | 1.000 | 1.000 | 1.000 | 0.1 ms | 0.2 ms |
| Hybrid (RRF) | 1.000 | 1.000 | 1.000 | 12.2 ms | 31.8 ms |
| Hybrid + Cross-Encoder Rerank | 1.000 | 1.000 | 1.000 | 755.3 ms | 1269.8 ms |

**Engineering trade-off:** On the 5-document seed corpus, all four retrieval variants achieve `1.000` Recall@1, while CPU cross-encoder reranking adds ~755 ms P50 latency. We keep the cross-encoder enabled by default because its calibrated `0..1` relevance probability (unlike raw RRF scores) cleanly separates answerable vs. unanswerable queries—driving the **100% abstention rate** with zero false positives. On GPU or quantized ONNX batching, cross-encoder latency drops below 40 ms.

## Quick Start (Zero API Keys Required)

### Option A — Local Python
```bash
git clone https://github.com/tiagoccepp/rag-docs-assistant.git
cd rag-docs-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn docrag.api:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.
- Toggle **Role: Employee** vs **Role: Executive** and click **RBAC Access Control** to see pre-retrieval filtering live.
- Click **Upload Docs** to drop your own `.pdf`, `.docx`, `.md`, `.csv`, `.html`, or `.txt` files and inspect the live **Deduplication & Auto-Tuning Report**.
- Switch between **Hybrid + Cross-Encoder**, **Dense Only**, and **BM25 Only** to compare retrieval traces and per-stage latencies.

### Option B — Docker Compose
```bash
docker compose up --build
```

### Connecting a Real LLM (Optional)
By default, `LLM_PROVIDER=extractive` runs 100% locally at $0 with verbatim extractive claims. To connect OpenAI, OpenRouter, Groq, or local Ollama, copy `.env.example` to `.env` and set:
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```
The exact same deterministic Python verifier (`docrag/grounding.py`) enforces verbatim quote verification on every LLM response.

## API Overview

- `GET /` — Interactive web UI
- `GET /health` — Active models, supported formats, and workspace status
- `GET /metrics` — Live observability (total queries, abstention rate, quotes verified, claims blocked, P50/P95 latency)
- `POST /workspaces/upload` — Create a new isolated workspace from uploaded files (parse → clean/dedup → auto-tune → index)
- `POST /workspaces/{workspace_id}/documents` — Incrementally add or overwrite documents in an existing workspace (O(1) vector reuse for unchanged chunks, immediate eviction of overwritten chunks)
- `DELETE /workspaces/{workspace_id}/documents/{doc_name}` — Remove a document, purge its stale vectors in `<1 ms`, and promote any cross-document deduplicated blocks
- `POST /workspaces/reset-default` — Restore the pre-seeded enterprise demo workspace in 1 click
- `POST /query` — Query with `workspace_id`, `role`, `retrieval_mode`, `use_rerank`, returning `answer`, `quotes[]` (with exact char `start`/`end`), `passages[]`, and per-stage `trace`

## Running Tests & Benchmarks

```bash
pytest -q                                   # 25 unit, incremental sync, RBAC, grounding & API tests (~1s)
python eval/run_benchmarks.py               # Neural retrieval ablation + red-team + RBAC audit
python eval/run_synthetic_stress_test.py    # Multi-format (.pdf/.docx/.html/.csv/.md) 50-question 70/30 stress test
```

In the 50-question multi-format stress test ([`eval/synthetic_stress_report.json`](eval/synthetic_stress_report.json)), VeriRAG passes **10/10 preprocessing & delta-sync invariants** (cross-format PDF↔MD exact dedup, DOCX↔MD near-dedup, PDF repeated header/page-number removal, HTML `<script>` stripping, 3/3 tables preserved), answers **97.1% (34/35)** of answerable queries with **100% factual accuracy (34/34)** and **100% verbatim quote integrity (43/43)**, refuses **100% (15/15)** of impossible/adversarial queries, and blocks **100% (50/50)** of red-team hallucination attempts.

## Known Limitations

- **Faithful to the documents, not ground truth:** If a source document contains an incorrect figure, a verbatim quote of it still passes verification. The guarantee is *"this is exactly what your documents say, and here is where."*
- **Scanned PDFs:** Text extraction uses `pypdf`; image-only scanned PDFs are detected and flagged in the ingestion report (OCR is intentionally omitted to keep the container lightweight).
- **In-memory workspace store:** Workspaces live in memory with TTL eviction for zero-infrastructure demos; swapping `HybridIndex` for Postgres + `pgvector` + `tsvector` is isolated to `docrag/retrieval.py`.

## License

MIT — see [`LICENSE`](LICENSE).
