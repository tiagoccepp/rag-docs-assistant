"""Grounding layer: every claim must be backed by a verbatim quote.

The LLM never gets to author the final answer unchecked. It proposes
*claims*, each with a `source` passage number and an exact `quote` copied
from that passage. This module then verifies, in code (not in a prompt):

1. the quote exists verbatim in the cited passage (whitespace and smart
   punctuation normalised, case-sensitive),
2. the quote is substantial (>= `MIN_QUOTE_WORDS` words),
3. every number in the claim statement also appears in its quote
   (blocks the classic "right sentence, wrong figure" hallucination),
4. the statement shares content words with its quote (blocks claims that
   cite an unrelated sentence).

Claims that fail any check are discarded and reported. If nothing
survives, the caller abstains. The user-facing answer is rebuilt from the
surviving claims only, so unverifiable text can never reach the user.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

MIN_QUOTE_WORDS = 3
MIN_STATEMENT_OVERLAP = 0.34  # share of statement content words found in quote

_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
        "\u201c": '"', "\u201d": '"', "\u201e": '"',
        "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
    }
)
_CITE_RE = re.compile(r"\s*\[\d+\]")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an the and or but is are was were be been being of to in on for with "
    "at by from as it its this that these those there their they you your we "
    "our not no so if than then also can could should would may might will "
    "shall do does did has have had per".split()
)


@dataclass
class Claim:
    statement: str
    source: int  # 1-based passage number
    quote: str


@dataclass
class VerifiedClaim:
    statement: str
    source: int
    quote: str  # exact text as it appears in the passage
    start: int  # char offsets of `quote` inside the passage text
    end: int
    source_name: str = ""
    section: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.source,
            "statement": self.statement,
            "quote": self.quote,
            "start": self.start,
            "end": self.end,
            "source": self.source_name,
            "section": self.section,
        }


@dataclass
class Rejection:
    claim: Claim
    reason: str


@dataclass
class VerificationReport:
    verified: list[VerifiedClaim] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)


def _norm(text: str) -> str:
    return text.translate(_PUNCT_MAP)


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUM_RE.findall(_norm(text))}


def _content_words(text: str) -> set[str]:
    return {stem(w) for w in _WORD_RE.findall(_norm(text).lower()) if w not in _STOP and len(w) > 1}


def find_quote(passage: str, quote: str) -> tuple[int, int] | None:
    """Locate `quote` verbatim in `passage`; return (start, end) offsets.

    Whitespace runs are interchangeable and typographic punctuation is
    folded (1:1 so offsets stay valid). Matching is otherwise exact.
    """
    q = _norm(quote).strip()
    if not q:
        return None
    tokens = q.split()
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    m = re.search(pattern, _norm(passage))
    return (m.start(), m.end()) if m else None


def verify_claims(claims: Sequence[Claim], passages: Sequence[Any]) -> VerificationReport:
    """Verify claims against passages (objects exposing .text/.source/.section)."""
    report = VerificationReport()
    seen: set[tuple[int, str]] = set()
    for c in claims:
        statement = _CITE_RE.sub("", c.statement or "").strip()
        quote = (c.quote or "").strip()
        if not statement or not quote:
            report.rejected.append(Rejection(c, "empty statement or quote"))
            continue
        if not (1 <= c.source <= len(passages)):
            report.rejected.append(Rejection(c, "cites a passage that does not exist"))
            continue
        passage = passages[c.source - 1]
        if len(quote.split()) < MIN_QUOTE_WORDS:
            report.rejected.append(Rejection(c, "quote too short to be evidence"))
            continue
        span = find_quote(passage.text, quote)
        if span is None:
            report.rejected.append(Rejection(c, "quote not found verbatim in passage"))
            continue
        missing = _numbers(statement) - _numbers(quote)
        if missing:
            report.rejected.append(
                Rejection(c, f"numbers not in quote: {', '.join(sorted(missing))}")
            )
            continue
        words = _content_words(statement)
        if words:
            overlap = len(words & _content_words(quote)) / len(words)
            if overlap < MIN_STATEMENT_OVERLAP:
                report.rejected.append(Rejection(c, "statement not supported by quote"))
                continue
        key = (c.source, _norm(quote).lower())
        if key in seen:
            continue
        seen.add(key)
        start, end = span
        report.verified.append(
            VerifiedClaim(
                statement=statement,
                source=c.source,
                quote=passage.text[start:end],
                start=start,
                end=end,
                source_name=getattr(passage, "source", ""),
                section=getattr(passage, "section", ""),
            )
        )
    return report


def parse_claims(raw: str) -> list[Claim] | None:
    """Parse the LLM's JSON claims. Returns None if the output is unusable.

    An explicit empty list (`{"claims": []}`) is valid and means "the
    context does not contain the answer".
    """
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    items = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    out: list[Claim] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            src = int(it.get("source"))
        except (TypeError, ValueError):
            continue
        out.append(
            Claim(
                statement=str(it.get("statement", "")),
                source=src,
                quote=str(it.get("quote", "")),
            )
        )
    return out


# --- extractive fallback (always verbatim by construction) -----------------

_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def candidate_sentences(text: str) -> list[str]:
    """Split a passage into quotable units: sentences, list items, table rows."""
    units: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or re.fullmatch(r"[|:\-\s]+", line):
            continue
        line = _LIST_PREFIX.sub("", line)
        if line.startswith("|"):
            units.append(line.strip("| "))  # verbatim substring of the row
            continue
        units.extend(_LIST_PREFIX.sub("", s.strip()) for s in _SENT_RE.split(line) if s.strip())
    return units


def extractive_claims(query: str, passages: Sequence[Any], limit: int = 3) -> list[Claim]:
    """Pick the passage sentences that best match the query, as claims.

    Used by the offline mock model and as a safety net when a real model
    returns malformed JSON. The statement equals the quote, so the answer
    is literally the document's own words.
    """
    q_terms = question_terms(query)
    scored: list[tuple[float, int, int, str]] = []
    for pn, p in enumerate(passages, start=1):
        for idx, sent in enumerate(candidate_sentences(p.text)):
            if len(sent.split()) < MIN_QUOTE_WORDS:
                continue
            terms = _content_words(sent)
            if not terms or not q_terms:
                continue
            hit = len(q_terms & terms)
            if hit == 0:
                continue
            # coverage of the query, lightly penalising very long sentences
            score = hit / len(q_terms) - 0.002 * max(0, len(sent.split()) - 30)
            scored.append((score, -pn, -idx, sent))
    scored.sort(reverse=True)
    if not scored:
        return []
    # keep only sentences close to the best one that cover enough of the question
    best = scored[0][0]
    kept = [x for x in scored if x[0] >= max(0.25, best * 0.4)]
    return [Claim(statement=s, source=-neg_pn, quote=s) for _, neg_pn, _, s in kept[:limit]]


def render_answer(verified: Sequence[VerifiedClaim]) -> str:
    """Compose the user-facing answer from verified claims only."""
    if len(verified) == 1:
        v = verified[0]
        return f"{v.statement.rstrip()} [{v.source}]"
    return "\n".join(f"- {v.statement.rstrip()} [{v.source}]" for v in verified)

# --- does the evidence address the *question*? -----------------------------
# Verbatim quotes prove the text is real, not that it answers what was asked.
# This gate checks that the distinctive words of the question are covered by
# the evidence. Words that are absent from the whole corpus carry the highest
# weight, so "dental insurance" or "stock ticker" cannot be waved through by
# an unrelated-but-real sentence.

_Q_STOP = frozenset(
    "what which who whom whose when where why how many much long often far old "
    "soon late early tell give list explain describe show get got need want fast quick quickly "
    "know mean there here please really exactly".split()
)


# Conservative lexical equivalences for the offline gate. A semantic embedding
# model is the real fix; this just stops obvious paraphrases from abstaining.
_CANON = {
    "cost": "price", "pricing": "price", "fee": "price", "charg": "price",
    "earn": "pay", "compensation": "pay", "payment": "pay", "paid": "pay",
    "certification": "certifi", "certified": "certifi", "certificate": "certifi",
    "retention": "retain", "deletion": "delet", "delete": "delet", "deleted": "delet",
}


def stem(word: str) -> str:
    """Tiny suffix stripper so employee/employees and require/required match."""
    w = word
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    else:
        for suf in ("ing", "ed", "ly", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
                w = w[: -len(suf)]
                break
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return _CANON.get(w, w)

def question_terms(question: str) -> set[str]:
    return {
        stem(w)
        for w in _WORD_RE.findall(_norm(question).lower())
        if w not in _STOP and w not in _Q_STOP and len(w) > 1
    }


def question_coverage(question: str, evidence: Sequence[str], weight=None) -> float:
    """Weighted share of the question's key terms present in the evidence.

    `weight(stemmed_term) -> float` is typically corpus IDF (unseen terms =
    heaviest). Without it every term counts 1.0. Returns 1.0 when the
    question has no key terms (nothing to check).
    """
    terms = question_terms(question)
    if not terms:
        return 1.0
    have = {stem(w) for w in _WORD_RE.findall(_norm(" ".join(evidence)).lower())}
    w = weight or (lambda _t: 1.0)
    total = sum(w(t) for t in terms)
    return sum(w(t) for t in terms if t in have) / total if total else 1.0
