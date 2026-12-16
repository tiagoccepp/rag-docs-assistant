# Spec 002: Code-Verified Verbatim Grounding and Abstention

Status: accepted
Verification: `tests/test_grounding.py`, `eval/run_benchmarks.py`

## Problem

Prompting an LLM to cite sources does not prevent fabricated quotes or altered numbers.

## Requirements

- **AC-002.1** Claims are parsed into `{statement, source, quote}` and verified in Python for exact verbatim substring match with `(start, end)` character offsets.
- **AC-002.2** Quotes shorter than 3 words or claims containing numbers absent from their quote are rejected.
- **AC-002.3** If retrieval relevance falls below threshold or zero claims survive verification, the response abstains with an explicit `abstain_reason`.
- **AC-002.4** Malformed LLM output falls back cleanly to extractive grounding rather than leaking raw text.
