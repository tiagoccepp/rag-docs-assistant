"""Tests for deterministic verbatim quote verification and anti-hallucination gates."""

import json

import pytest

from docrag.config import Settings
from docrag.generate import ABSTENTION_MESSAGE, BaseLLM, generate_answer
from docrag.grounding import Claim, find_quote, parse_claims, verify_claims
from docrag.retrieval import RetrievedPassage

PASSAGE = (
    "# Travel Guidelines\n\n"
    "Hotel stays are capped at USD 190 per night standard.\n"
    "Daily meal allowance is USD 65 per day; alcohol is not reimbursable.\n"
)


def _ctx(text: str = PASSAGE, score: float = 0.92) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            chunk_id="c-0",
            text=text,
            source="03-expense-travel-policy.md",
            section="Travel Guidelines",
            kind="prose",
            score=score,
            rerank_score=score,
        )
    ]


@pytest.fixture()
def settings() -> Settings:
    return Settings(embedding_backend="hash", rerank_backend="lexical", llm_provider="extractive")


class ScriptedLLM(BaseLLM):
    name = "scripted-test"

    def __init__(self, raw: str) -> None:
        self.raw = raw

    def complete(self, system: str, user: str) -> str:
        return self.raw


def _json(*items) -> str:
    return json.dumps({"claims": [{"statement": s, "source": n, "quote": q} for s, n, q in items]})


def test_find_quote_exact_and_normalized_punctuation():
    span = find_quote(PASSAGE, "capped at USD 190 per night")
    assert span is not None
    assert PASSAGE[span[0] : span[1]] == "capped at USD 190 per night"

    smart = "The CEO\u2019s salary is\u00a0USD 450,000."
    s2 = find_quote(smart, "CEO's salary is USD 450,000.")
    assert s2 is not None


def test_verify_claims_blocks_fabricated_quote_wrong_number_and_unrelated_claim():
    bad = [
        Claim("Hotels cap at USD 220.", 1, "Hotel stays are capped at USD 220 per night"),
        Claim("Hotels cap at USD 300 per night.", 1, "Hotel stays are capped at USD 190 per night"),
        Claim("Employees get free gym access.", 1, "Daily meal allowance is USD 65 per day"),
    ]
    rep = verify_claims(bad, _ctx())
    assert not rep.verified
    assert len(rep.rejected) == 3


def test_hallucinated_claim_dropped_while_valid_claim_survives(settings):
    raw = _json(
        ("Hotel stays are capped at USD 190 per night.", 1, "Hotel stays are capped at USD 190 per night standard."),
        ("Employees receive free flights for family.", 1, "Employees receive free flights for family members."),
    )
    g = generate_answer("What is the hotel cap per night?", _ctx(), settings=settings, llm=ScriptedLLM(raw))
    assert not g.abstained
    assert "family" not in g.answer
    assert len(g.quotes) == 1
    assert len(g.rejected) == 1


def test_all_fabricated_claims_force_abstention(settings):
    raw = _json(("The cap is USD 999.", 1, "The cap is USD 999 per night."))
    g = generate_answer("What is the hotel cap?", _ctx(), settings=settings, llm=ScriptedLLM(raw))
    assert g.abstained
    assert g.answer == ABSTENTION_MESSAGE
    assert g.abstain_reason == "no_claim_passed_verification"


def test_unrelated_real_quote_blocked_by_question_coverage(settings):
    raw = _json(("Hotel stays are capped at USD 190 per night.", 1, "Hotel stays are capped at USD 190 per night standard."))
    g = generate_answer("Does the company offer dental insurance?", _ctx(), settings=settings, llm=ScriptedLLM(raw))
    assert g.abstained
    assert g.abstain_reason == "evidence_does_not_address_question"


def test_malformed_llm_output_never_reaches_user(settings):
    g = generate_answer(
        "What is the hotel cap per night?",
        _ctx(),
        settings=settings,
        llm=ScriptedLLM("Sure! The hotel cap is USD 999 per night [1]."),
    )
    assert "999" not in g.answer
    assert "190" in g.answer
    assert g.quotes and g.quotes[0]["quote"] in PASSAGE


def test_parse_claims_handles_markdown_fences():
    raw = "```json\n" + _json(("A", 1, "one two three")) + "\n```"
    parsed = parse_claims(raw)
    assert parsed is not None and len(parsed) == 1


def test_table_data_row_selected_over_header_and_unknown_entity_abstains(settings):
    table_passage = [
        RetrievedPassage(
            chunk_id="t-1",
            text=(
                "# Merchant Verification Tiers\n\n"
                "| Merchant Tier | Monthly Volume Cap | KYB Review SLA |\n"
                "|---|---|---|\n"
                "| Tier 1 Sandbox | USD 10,000 | Instant automated |\n"
                "| Tier 2 Growth | USD 500,000 | 4 business hours |\n"
            ),
            source="02-compliance-kyc.docx",
            section="Merchant Verification Tiers",
            kind="table",
            score=0.95,
            rerank_score=0.95,
        )
    ]
    ok = generate_answer(
        "What is the monthly volume cap and KYB review SLA for Tier 2 Growth?",
        table_passage,
        settings=settings,
    )
    assert not ok.abstained
    assert "500,000" in ok.answer
    assert "4 business hours" in ok.answer

    # Plausible domain trap asking for non-existent Tier 4 Sovereign must abstain, NOT return the table header
    trap = generate_answer(
        "What is the monthly volume cap for Tier 4 Sovereign?",
        table_passage,
        settings=settings,
    )
    assert trap.abstained


def test_overview_queries_return_verified_quotes_even_without_literal_overlap(settings):
    # Broad questions like "tell me about the terms and conditions" or "summarize this document"
    # share little literal vocabulary with policy text, yet should return grounded key excerpts.
    low_score_ctx = _ctx(score=0.25)
    for query in (
        "tell me about the terms and conditions",
        "summarize this document",
        "what is this policy about?",
    ):
        g = generate_answer(query, low_score_ctx, settings=settings)
        assert not g.abstained, f"Expected verified answer for overview query: {query!r}"
        assert len(g.quotes) >= 1
        assert g.quotes[0]["quote"] in PASSAGE


def test_unanswerable_queries_still_abstain(settings):
    for query in (
        "Does Meridian Cloud offer dental insurance?",
        "What is the refund policy for Mars flights?",
    ):
        g = generate_answer(query, _ctx(), settings=settings)
        assert g.abstained, f"Expected abstention for unanswerable query: {query!r}"


def test_llm_provider_error_falls_back_gracefully_to_extractive(settings):
    class FailingLLM(BaseLLM):
        name = "failing-test"

        def complete(self, system: str, user: str) -> str:
            raise RuntimeError("upstream 503 unavailable")

    g = generate_answer(
        "What is the hotel cap per night?",
        _ctx(),
        settings=settings,
        llm=FailingLLM(),
    )
    assert not g.abstained
    assert "190" in g.answer
    assert g.quotes and g.quotes[0]["quote"] in PASSAGE


def test_overly_conservative_llm_on_overview_query_falls_back_to_verified_excerpts(settings):
    g = generate_answer(
        "tell me about the terms and conditions",
        _ctx(score=0.25),
        settings=settings,
        llm=ScriptedLLM('{"claims": []}'),
    )
    assert not g.abstained
    assert len(g.quotes) >= 1
    assert g.quotes[0]["quote"] in PASSAGE



