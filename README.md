# RAG Docs Assistant — answers backed by exact quotes, or an honest "I don't know"

Hybrid-search RAG (vector + BM25 fused with RRF, reranked) where **the model is not trusted to write the final answer**. It proposes claims, each with a verbatim quote from a retrieved passage. Code then verifies every quote against the source text, drops anything it cannot prove, and abstains if nothing survives.

![Python](https://img.shields.io/badge/python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/fastapi-API-green) ![Tests](https://img.shields.io/badge/tests-79%20offline-success) ![License](https://img.shields.io/badge/license-MIT-yellow)

**[Live demo — no install](https://tiagoccepp.github.io/rag-docs-assistant/?demo=1)** (pre-recorded responses from the grounded pipeline).

![RAG Docs Assistant demo UI](https://github.com/tiagoccepp/rag-docs-assistant/raw/main/docs/img/ui.png)

## The problem

Keyword search misses paraphrases. Pure vector search misses exact terms (prices, limits, SLAs). LLM-only answers hallucinate, and "please cite your sources" in a prompt does not stop a model from citing a source that never said it.

## What makes the answers trustworthy

```
question → hybrid retrieval (vector + BM25, RRF) → rerank → LLM drafts claims as JSON
        → VERIFIER (code, not a prompt) → answer rebuilt from verified claims only
```

Each claim is `{statement, source, quote}`. A claim is kept only if all four checks pass:

| Check | Blocks |
|---|---|
| `quote` appears **verbatim** in the cited passage (whitespace and smart quotes normalised, case-sensitive) | invented or paraphrased evidence |
| quote has at least 3 words | trivial "evidence" |
| every number in `statement` also appears in `quote` | right sentence, wrong figure |
| `statement` shares key terms with `quote` | a real quote attached to an unrelated claim |

Then two answer-level gates run:

1. **Retrieval gate:** nothing scored high enough, so abstain.
2. **Question-coverage gate:** the verified evidence must cover the question's distinctive terms (IDF-weighted; words absent from the corpus weigh the most). A real sentence that does not answer *this* question no longer passes as an answer.

If the model returns malformed output, it is never shown. The system falls back to extracting the documents' own sentences. The API returns the exact quote with character offsets (`quotes[].start/end`), and the UI highlights that span inside the source passage.

## Measured behaviour

`python eval/run_grounding_evals.py` (offline, deterministic, committed report in `eval/grounding_report.json`):

| Metric | Result |
|---|---|
| Quotes that are verbatim substrings of their passage (independent check) | **100%** (56/56) |
| Fabricated answers blocked from a deliberately hallucinating "red-team" model (invented quote, altered number, unrelated claim) | **100%** (46/46) |
| Unanswerable questions correctly refused (n=14) | **93%** |
| Answerable questions answered (n=32) | 81% (96% of those contain the expected facts) |

The offline model is extractive and lexical, so some paraphrased questions are refused rather than risk a wrong answer. A real LLM answers more of them; the verifier applies to it identically.

## 60-second run

```bash
git clone https://github.com/tiagoccepp/rag-docs-assistant && cd rag-docs-assistant
pip install -r requirements.txt
./demo.sh   # offline mode, sample docs auto-loaded — then open /ui
```

```bash
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question":"What is the hotel cap per night?","top_k":5}'
# → {"answer": "Hotel cap is **USD 180 per night** (USD 250 in San Francisco, London, and Tokyo). [1]",
#    "abstained": false,
#    "quotes": [{"n": 1, "quote": "Hotel cap is **USD 180 per night** (USD 250 in San Francisco, London, and Tokyo).",
#                "source": "03-expense-policy.md", "section": "Travel", "start": 95, "end": 176}]}
```

## Stack

| Layer | Choice |
|---|---|
| API | FastAPI + SSE streaming (`sse-starlette`) |
| Vector + FTS | Postgres 16 + pgvector (HNSW) + `tsvector` (in-memory fallback offline) |
| Embeddings | `all-MiniLM-L6-v2` locally; hash-embedding fallback for tests |
| Rerank | Cohere / OpenAI pointwise, local scorer fallback |
| Generation | OpenAI-compatible chat completions with free-model rotation; deterministic extractive mock offline |
| Grounding | `src/grounding.py`: verbatim quote verification, number and support checks, question-coverage gate |
| Deploy | Docker Compose (api + postgres) |

## Repo map

```
src/  config, ingest, embeddings, retrieval, rerank, grounding, generate, evals, api
tests/ 79 offline tests (grounding, hallucination blocking, API contract, retrieval)
eval/ golden_qa.json (32 pairs) + run_evals.py + run_grounding_evals.py (red-team)
data/sample_docs/ 4 synthetic company docs
```

## Tests & evals

```bash
pytest -q                                   # 79 offline tests
python eval/run_evals.py --min-mean 0.35    # faithfulness, relevancy, ctx precision/recall
python eval/run_grounding_evals.py          # quote integrity, abstention, red-team (exit 1 on regression)
```

## Known limitations

- **Faithful to the documents, not to the truth.** If a document is wrong or poisoned, a verbatim quote of it still verifies. The guarantee is "this is what your documents say, here is where".
- The offline coverage gate is lexical (with a small synonym map). Semantic embeddings would reduce false refusals.
- The Markdown chunker flattens line breaks inside a chunk (lists show as one line) and the default chunk size (512 tokens) exceeds the 256-token window of `all-MiniLM-L6-v2`. Table-aware chunking and corpus-level auto-tuning of chunk size/overlap are the next planned step.

## License

MIT — see `LICENSE`.
