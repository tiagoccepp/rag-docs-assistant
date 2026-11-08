# RAG Docs Assistant — cited answers over company docs, or honest abstention

Retrieval-Augmented Generation assistant with hybrid search (vector + full-text fused with RRF), reranking, and cited answer generation that says "I don't know" when the docs don't contain the answer.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/fastapi-API-green) ![Tests](https://img.shields.io/badge/tests-51%20offline-success) ![License](https://img.shields.io/badge/license-MIT-yellow)

🚀 **[Try the live demo — no install](https://tiagoccepp.github.io/rag-docs-assistant/?demo=1)** — pre-recorded real responses, loads in seconds.

![RAG Docs Assistant demo UI](https://github.com/tiagoccepp/rag-docs-assistant/raw/main/docs/img/ui.png)

## The problem

Keyword search misses paraphrases; pure vector search misses exact terms (prices, limits, SLAs); LLM-only answers hallucinate. This project combines both retrieval signals, reranks, and forces the generator to cite sources — or abstain.

## 60-second run

```bash
git clone https://github.com/tiagoccepp/rag-docs-assistant && cd rag-docs-assistant
pip install -r requirements.txt
./demo.sh   # offline mode, sample docs auto-loaded — then open /ui
```

```bash
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What does the Team plan cost?","top_k":5}'
# → {"answer": "... USD 12 per user per month ... [2]", "citations": [2], "abstained": false}
```

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI + SSE streaming (`sse-starlette`) |
| Vector + FTS | Postgres 16 + pgvector (HNSW) + `tsvector` (in-memory fallback offline) |
| Embeddings | `all-MiniLM-L6-v2` locally; hash-embedding fallback for tests |
| Rerank | Cohere / OpenAI pointwise, local scorer fallback |
| Generation | OpenAI chat completions, deterministic mock fallback |
| Deploy | Docker Compose (api + postgres) |

## How it works

Structure-aware Markdown chunking (512 tokens + overlap) → hybrid vector + BM25 retrieval fused with RRF → rerank → cited generation with score-based abstention. No API keys needed for tests, evals, or demo.

## Repo map

```
src/  config, ingest, embeddings, retrieval, rerank, generate, evals, api
tests/ 51 offline tests (hash embeddings, in-memory retriever, mock LLM)
eval/ golden_qa.json (32 pairs) + run_evals.py
data/sample_docs/ 4 synthetic company docs
```

## Tests & evals

```bash
pytest -q                              # 51 offline tests
python eval/run_evals.py --min-mean 0.35   # faithfulness, relevancy, ctx precision/recall
```

## License

MIT — see `LICENSE`. *(Note: add an MIT `LICENSE` file to the repo; the original README claims MIT but no license file is currently present.)*
