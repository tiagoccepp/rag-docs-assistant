# AGENTS.md

Working agreement for contributors and coding assistants.

## Workflow

1. Behavior changes start in `specs/`. Update the spec before changing code.
2. Add or update a failing test in `tests/` or a benchmark case in `eval/benchmark_qa.json`.
3. Implement the smallest change that passes.
4. Keep `docs/traceability.md` and `README.md` aligned with verified results.

## Invariants

- Pre-retrieval RBAC filters passages by caller role before scoring; restricted content never reaches reranking or generation.
- Every returned claim must pass deterministic substring verification (`passage[start:end] == quote`) and numeric consistency checks against the quote.
- Unverified claims are dropped; if no verified claim survives, the service abstains rather than guessing.
- Incremental workspace updates reuse unchanged chunk embeddings via SHA-256 content hashes and evict deleted documents immediately.
- No secrets in tracked files. `scripts/check_secrets.py` runs in CI.

## Verification

```text
ruff check docrag tests eval scripts
mypy docrag
pytest -q
python scripts/check_secrets.py
```
