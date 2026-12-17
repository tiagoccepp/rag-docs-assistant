"""Deterministic grounding & verbatim quote verification.

The LLM is never trusted to author unchecked prose. It outputs structured JSON
claims `{statement, source, quote}`. This module verifies every claim in code:

1. `quote` exists VERBATIM in the cited passage (whitespace and smart quotes
   normalized, case-sensitive) -> exact `(start, end)` character offsets.
2. `quote` is substantial (>= `MIN_QUOTE_WORDS` words).
3. Every number in `statement` also appears in `quote` (blocks wrong-figure
   hallucinations).
4. `statement` shares content words with `quote` (blocks unrelated quotes).

Unverified claims are dropped and counted. If nothing survives, the system
abstains rather than guessing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

MIN_QUOTE_WORDS = 3
MIN_STATEMENT_OVERLAP = 0.34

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
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")

_STOP = frozenset(
    "a an the and or but is are was were be been being of to in on for with "
    "at by from as it its this that these those there their they you your we "
    "our not no so if than then also can could should would may might will "
    "shall do does did has have had per".split()
)
_Q_STOP = frozenset(
    "what which who whom whose when where why how many much long often far old "
    "soon late early tell give list explain describe show get got need want "
    "fast quick quickly know mean there here please really exactly".split()
)
_CANON = {
    "cost": "price", "pricing": "price", "fee": "price", "charg": "price",
    "earn": "pay", "compensation": "pay", "payment": "pay", "paid": "pay", "salar": "pay",
    "certification": "certifi", "certified": "certifi", "certificate": "certifi",
    "retention": "retain", "deletion": "delet", "delete": "delet", "deleted": "delet",
}


def _norm(text: str) -> str:
    return text.translate(_PUNCT_MAP)


def stem(word: str) -> str:
    w = word.lower()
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


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUM_RE.findall(_norm(text))}


def _content_words(text: str) -> set[str]:
    return {
        stem(w)
        for w in _WORD_RE.findall(_norm(text).lower())
        if w not in _STOP and (len(w) > 1 or w.isdigit())
    }


def question_terms(question: str) -> set[str]:
    return {
        stem(w)
        for w in _WORD_RE.findall(_norm(question).lower())
        if w not in _STOP and w not in _Q_STOP and (len(w) > 1 or w.isdigit())
    }


_MID_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9-]{2,}\b")


def missing_named_entities(question: str, texts: Sequence[str]) -> list[str]:
    """Return mid-sentence capitalized proper nouns / codes in `question` absent from `texts`.

    Blocks 'Frankenstein' answers where generic words ('support', 'instant', 'settlement')
    match across chunks while the actual subject entity ('FedNow', 'Solana', 'Azure') is absent.
    """
    q_clean = _norm(question).strip()
    if not q_clean:
        return []
    # Strip the very first token of the sentence so sentence-initial capitalization isn't treated as a proper noun
    parts = q_clean.split(None, 1)
    if len(parts) < 2:
        return []
    tail = parts[1]
    have = {stem(w) for w in _WORD_RE.findall(_norm(" ".join(texts)).lower())}
    missing: list[str] = []
    for raw_ent in _MID_ENTITY_RE.findall(tail):
        sub_tokens = [w for w in _WORD_RE.findall(raw_ent.lower()) if len(w) > 1 or w.isdigit()]
        if not sub_tokens:
            continue
        if all(t in _STOP or t in _Q_STOP for t in sub_tokens):
            continue
        if any(stem(t) not in have for t in sub_tokens if t not in _STOP and t not in _Q_STOP):
            missing.append(raw_ent)
    return missing


def question_coverage(
    question: str,
    evidence: Sequence[str],
    weight: Callable[[str], float] | None = None,
) -> float:
    """IDF-weighted share of the question's distinctive terms covered by evidence."""
    terms = question_terms(question)
    if not terms:
        return 1.0
    have = {stem(w) for w in _WORD_RE.findall(_norm(" ".join(evidence)).lower())}
    w = weight or (lambda _t: 1.0)
    total = sum(w(t) for t in terms)
    return sum(w(t) for t in terms if t in have) / total if total else 1.0


@dataclass
class Claim:
    statement: str
    source: int  # 1-based passage index
    quote: str


@dataclass
class VerifiedClaim:
    statement: str
    source: int
    quote: str  # verbatim substring of passage
    start: int
    end: int
    source_name: str = ""
    section: str = ""
    page: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.source,
            "statement": self.statement,
            "quote": self.quote,
            "start": self.start,
            "end": self.end,
            "source": self.source_name,
            "section": self.section,
            "page": self.page,
        }


@dataclass
class Rejection:
    claim: Claim
    reason: str


@dataclass
class VerificationReport:
    verified: list[VerifiedClaim] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)


def find_quote(passage: str, quote: str) -> tuple[int, int] | None:
    """Locate `quote` verbatim in `passage`, returning `(start, end)` offsets."""
    q = _norm(quote).strip()
    if not q:
        return None
    tokens = q.split()
    pattern = r"\s+".join(re.escape(t) for t in tokens)
    m = re.search(pattern, _norm(passage))
    return (m.start(), m.end()) if m else None


def verify_claims(claims: Sequence[Claim], passages: Sequence[Any]) -> VerificationReport:
    report = VerificationReport()
    seen: set[tuple[int, str]] = set()
    for c in claims:
        statement = _CITE_RE.sub("", c.statement or "").strip()
        quote = (c.quote or "").strip()
        if not statement or not quote:
            report.rejected.append(Rejection(c, "empty statement or quote"))
            continue
        if not (1 <= c.source <= len(passages)):
            report.rejected.append(Rejection(c, "cites a non-existent passage"))
            continue
        passage = passages[c.source - 1]
        if len(quote.split()) < MIN_QUOTE_WORDS:
            report.rejected.append(Rejection(c, "quote too short to be evidence"))
            continue
        span = find_quote(passage.text, quote)
        if span is None:
            report.rejected.append(Rejection(c, "quote not found verbatim in passage"))
            continue
        missing_nums = _numbers(statement) - _numbers(quote)
        if missing_nums:
            report.rejected.append(
                Rejection(c, f"numbers not in quote: {', '.join(sorted(missing_nums))}")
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
                page=getattr(passage, "page", None),
            )
        )
    return report


def parse_claims(raw: str) -> list[Claim] | None:
    """Parse JSON claims from LLM output; return None if malformed."""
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
        raw_src = it.get("source")
        if raw_src is None:
            continue
        try:
            src = int(raw_src)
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


def table_header_text(text: str) -> str:
    """Return Markdown table header row(s) (lines immediately preceding a |---| separator)."""
    lines = [ln.strip() for ln in text.splitlines()]
    headers: list[str] = []
    for i, s in enumerate(lines):
        if s.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"[|:\-\s]+", lines[i + 1]):
            headers.append(s.strip("| ").strip())
    return " ".join(headers)


def candidate_units(text: str) -> list[str]:
    """Split a passage into verbatim quotable units: sentences, list items, table data rows."""
    units: list[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("#") or re.fullmatch(r"[|:\-\s]+", s):
            continue
        if s.startswith("|"):
            # Skip table column-header row (line right above |---|---|); only emit factual data rows
            if i + 1 < len(lines) and re.fullmatch(r"[|:\-\s]+", lines[i + 1].strip()):
                continue
            units.append(s.strip("| ").strip())
            continue
        if _LIST_PREFIX.match(s):
            item = _LIST_PREFIX.sub("", s).strip()
            if item and len(item.split()) <= 50:
                units.append(item)
                continue
        s = _LIST_PREFIX.sub("", s)
        for sent in _SENT_RE.split(s):
            sent = _LIST_PREFIX.sub("", sent.strip())
            if sent:
                units.append(sent)
    return units


_OVERVIEW_RE = re.compile(
    r"(?i)\b(?:summarize|summary|overview|main\s+points?|key\s+points?|"
    r"what\s+(?:is|are)\s+th(?:is|ese)\s+(?:doc|document|policy|file|pdf|page|handbook|guide|contract)|"
    r"what\s+are\s+the\s+main|tell\s+me\s+about|terms\s+and\s+conditions|resum[ie]|"
    r"de\s+qu[eé]\s+trata|puntos\s+principales|t[eé]rminos\s+y\s+condiciones)\b"
)


def is_overview_query(query: str) -> bool:
    """True for broad summary or general-topic questions whose terms may not appear verbatim."""
    return bool(_OVERVIEW_RE.search(query))


def extractive_claims(
    query: str,
    passages: Sequence[Any],
    limit: int = 3,
    weight: Callable[[str], float] | None = None,
) -> list[Claim]:
    """Select the highest-relevance verbatim units directly from retrieved passages."""
    q_terms = question_terms(query)
    if not q_terms:
        return []
    w = weight or (lambda _t: 1.0)
    total_w = sum(w(t) for t in q_terms) or 1.0
    scored: list[tuple[float, int, int, str]] = []
    for pn, p in enumerate(passages, start=1):
        sec_terms = _content_words(getattr(p, "section", ""))
        hdr_terms = _content_words(table_header_text(p.text))
        schema_terms = sec_terms | hdr_terms
        non_schema_q = q_terms - schema_terms
        for idx, unit in enumerate(candidate_units(p.text)):
            if len(unit.split()) < MIN_QUOTE_WORDS:
                continue
            terms = _content_words(unit)
            if not terms:
                continue
            direct_hit = sum(w(t) for t in q_terms if t in terms)
            if direct_hit == 0:
                continue
            # Schema/header bonus applies only when the row matches entity terms beyond column headers
            has_entity = (not non_schema_q) or bool(terms & non_schema_q)
            sec_bonus = (
                0.45 * sum(w(t) for t in q_terms if t not in terms and t in schema_terms)
                if has_entity
                else 0.0
            )
            rank_bonus = 0.08 / pn
            score = (direct_hit + sec_bonus) / total_w + rank_bonus
            scored.append((score, -pn, -idx, unit))
    scored.sort(reverse=True)
    if not scored:
        if is_overview_query(query):
            fallback: list[Claim] = []
            for pn, p in enumerate(passages[:limit], start=1):
                for unit in candidate_units(p.text):
                    if len(unit.split()) >= 5:
                        fallback.append(Claim(statement=unit, source=pn, quote=unit))
                        break
            return fallback
        return []
    best = scored[0][0]
    kept = [x for x in scored if x[0] >= max(0.25, best * 0.55)]
    return [Claim(statement=u, source=-neg_pn, quote=u) for _, neg_pn, _, u in kept[:limit]]


def render_answer(verified: Sequence[VerifiedClaim]) -> str:
    if len(verified) == 1:
        v = verified[0]
        return f"{v.statement.rstrip()} [{v.source}]"
    return "\n".join(f"- {v.statement.rstrip()} [{v.source}]" for v in verified)
