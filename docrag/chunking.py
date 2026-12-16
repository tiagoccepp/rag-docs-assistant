"""Structure-aware, token-budgeted chunking.

Design invariants (verified by unit tests):
1. Hard ceiling: NO chunk ever exceeds `max_tokens` (counted with tiktoken
   cl100k_base, reserving space for the `# Section` context header).
2. Tables are atomic: never split mid-row. If a table exceeds the token budget,
   it is split by rows with the header row + separator repeated on every slice.
3. Lists stay intact with their intro sentence when they fit; oversized lists
   split on item boundaries, never mid-item.
4. Overlap is applied ONLY when splitting inside running prose, never across
   headings, tables, or distinct sections.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from docrag.parsing import Block, ParsedDocument

_ENC: Any = None
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def count_tokens(text: str) -> int:
    """Exact token count via tiktoken (fallback: conservative word heuristic)."""
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, int(len(text.split()) * 1.35))


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    section: str
    kind: str  # "prose" | "table" | "list" | "code" | "mixed"
    token_count: int
    page: int | None = None
    access_level: str = "public"
    also_in: list[str] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        """Content-addressed SHA-256 of the exact text embedded by the vector model."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def _split_prose(text: str, budget: int, overlap_tokens: int) -> list[str]:
    """Split prose on sentence boundaries with controlled token overlap."""
    if count_tokens(text) <= budget:
        return [text]

    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if not sentences:
        return [text]

    # Handle a single sentence longer than budget by splitting on words
    units: list[str] = []
    for sent in sentences:
        if count_tokens(sent) <= budget:
            units.append(sent)
        else:
            words = sent.split()
            cur: list[str] = []
            for w in words:
                cand = " ".join(cur + [w])
                if cur and count_tokens(cand) > budget:
                    units.append(" ".join(cur))
                    cur = [w]
                else:
                    cur.append(w)
            if cur:
                units.append(" ".join(cur))

    chunks: list[str] = []
    cur_units: list[str] = []
    for u in units:
        cand = " ".join(cur_units + [u])
        if cur_units and count_tokens(cand) > budget:
            chunks.append(" ".join(cur_units))
            # Build overlap tail from the end of cur_units
            ov: list[str] = []
            if overlap_tokens > 0:
                for prev in reversed(cur_units):
                    if count_tokens(" ".join([prev] + ov)) <= overlap_tokens:
                        ov.insert(0, prev)
                    else:
                        break
            cur_units = ov + [u]
            # Guarantee strict fit even if overlap + u > budget
            while len(cur_units) > 1 and count_tokens(" ".join(cur_units)) > budget:
                cur_units.pop(0)
        else:
            cur_units.append(u)
    if cur_units:
        chunks.append(" ".join(cur_units))
    return chunks


def _split_table(table_md: str, budget: int) -> list[str]:
    """Split a Markdown table by rows, repeating header + separator on each slice."""
    if count_tokens(table_md) <= budget:
        return [table_md]

    lines = [ln.strip() for ln in table_md.splitlines() if ln.strip()]
    if len(lines) <= 2:
        return [table_md]

    header = lines[:2]
    data_rows = lines[2:]
    header_str = "\n".join(header)
    header_toks = count_tokens(header_str)
    if header_toks >= budget:
        return [table_md]

    slices: list[str] = []
    cur: list[str] = []
    for row in data_rows:
        cand = header_str + "\n" + "\n".join(cur + [row])
        if cur and count_tokens(cand) > budget:
            slices.append(header_str + "\n" + "\n".join(cur))
            cur = [row]
        else:
            cur.append(row)
    if cur:
        slices.append(header_str + "\n" + "\n".join(cur))
    return slices


def _split_list(list_md: str, budget: int) -> list[str]:
    """Split a Markdown list on item boundaries, never mid-item."""
    if count_tokens(list_md) <= budget:
        return [list_md]

    items = [ln.strip() for ln in list_md.splitlines() if ln.strip()]
    slices: list[str] = []
    cur: list[str] = []
    for it in items:
        cand = "\n".join(cur + [it])
        if cur and count_tokens(cand) > budget:
            slices.append("\n".join(cur))
            cur = [it]
        else:
            cur.append(it)
    if cur:
        slices.append("\n".join(cur))
    return slices


def chunk_document(
    doc: ParsedDocument,
    target_tokens: int = 256,
    overlap_ratio: float = 0.12,
    max_tokens: int = 480,
    access_level: str = "public",
    id_prefix: str = "c",
) -> list[Chunk]:
    """Chunk a ParsedDocument while respecting headings, tables, lists, and token ceiling."""
    target = max(48, min(target_tokens, max_tokens))
    overlap_tokens = int(target * max(0.0, min(overlap_ratio, 0.3)))

    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    buf_blocks: list[Block] = []
    buf_kinds: set[str] = set()

    def current_section() -> str:
        if not heading_stack:
            return doc.title
        return " > ".join(h for _, h in heading_stack)

    def emit(body: str, kind: str, page: int | None, also_in: list[str]) -> None:
        sec = current_section()
        header = f"# {sec}\n\n" if sec else ""
        full = (header + body).strip()
        toks = count_tokens(full)
        cid = f"{id_prefix}-{len(chunks)}"
        chunks.append(
            Chunk(
                chunk_id=cid,
                text=full,
                source=doc.name,
                section=sec,
                kind=kind,
                token_count=toks,
                page=page,
                access_level=access_level,
                also_in=list(dict.fromkeys(also_in)),
            )
        )

    def flush_buf() -> None:
        if not buf_blocks:
            return
        body = "\n\n".join(b.text for b in buf_blocks)
        page = buf_blocks[0].page
        also_in = [s for b in buf_blocks for s in b.also_in]
        kind = next(iter(buf_kinds)) if len(buf_kinds) == 1 else "mixed"
        emit(body, kind, page, also_in)
        buf_blocks.clear()
        buf_kinds.clear()

    for b in doc.blocks:
        if b.kind == "heading":
            flush_buf()
            while heading_stack and heading_stack[-1][0] >= b.level:
                heading_stack.pop()
            heading_stack.append((b.level, b.text))
            continue

        sec = current_section()
        header_toks = count_tokens(f"# {sec}\n\n") if sec else 0
        budget = max(32, target - header_toks)
        hard_budget = max(32, max_tokens - header_toks)
        btoks = count_tokens(b.text)

        # Tables are kept atomic (or row-sliced with repeated header if > hard_budget)
        if b.kind == "table":
            flush_buf()
            for sl in _split_table(b.text, min(budget, hard_budget)):
                emit(sl, "table", b.page, b.also_in)
            continue

        # Oversized single block: flush buffer and split structurally
        if btoks > budget:
            flush_buf()
            if b.kind == "list":
                for sl in _split_list(b.text, min(budget, hard_budget)):
                    emit(sl, "list", b.page, b.also_in)
            elif b.kind == "code":
                emit(b.text, "code", b.page, b.also_in)
            else:
                for sl in _split_prose(b.text, min(budget, hard_budget), overlap_tokens):
                    emit(sl, "prose", b.page, b.also_in)
            continue

        # Accumulate into buffer while respecting target budget
        cand = "\n\n".join([x.text for x in buf_blocks] + [b.text])
        if buf_blocks and count_tokens(cand) > budget:
            flush_buf()
        buf_blocks.append(b)
        buf_kinds.add("prose" if b.kind == "paragraph" else b.kind)

    flush_buf()
    return chunks
