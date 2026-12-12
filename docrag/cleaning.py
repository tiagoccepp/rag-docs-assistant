"""Document cleaning and deduplication with full provenance tracking.

1. Strips boilerplate: repeated page headers/footers, page numbers ("Page 3 of 12"),
   control characters, and excessive blank lines.
2. Exact deduplication: SHA-256 over normalized block text.
3. Near-duplicate detection: 5-word shingle Jaccard similarity (>= 0.85) over
   prose blocks so copy-pasted paragraphs with minor edits don't pollute retrieval.
4. Provenance: every removed duplicate is recorded in the CleaningReport and
   attached to the surviving block's `also_in` list.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

from docrag.parsing import Block, ParsedDocument

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-)\s*$",
    re.IGNORECASE,
)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class DedupEntry:
    source: str
    kept_source: str
    kind: str  # "exact" | "near"
    similarity: float
    preview: str


@dataclass
class CleaningReport:
    documents_in: int = 0
    blocks_in: int = 0
    boilerplate_removed: int = 0
    exact_duplicates_removed: int = 0
    near_duplicates_removed: int = 0
    blocks_out: int = 0
    tables_preserved: int = 0
    lists_preserved: int = 0
    duplicates: list[DedupEntry] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "documents_in": self.documents_in,
            "blocks_in": self.blocks_in,
            "boilerplate_removed": self.boilerplate_removed,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "near_duplicates_removed": self.near_duplicates_removed,
            "blocks_out": self.blocks_out,
            "tables_preserved": self.tables_preserved,
            "lists_preserved": self.lists_preserved,
            "duplicates": [
                {
                    "source": d.source,
                    "kept_source": d.kept_source,
                    "kind": d.kind,
                    "similarity": round(d.similarity, 3),
                    "preview": d.preview,
                }
                for d in self.duplicates[:25]
            ],
        }


def _normalize_text(text: str) -> str:
    text = _CTRL_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _fingerprint(text: str) -> str:
    norm = " ".join(_WORD_RE.findall(text.lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _shingles(text: str, k: int = 5) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _find_repeated_page_furniture(doc: ParsedDocument) -> set[str]:
    """Identify short headers/footers repeated across >= 3 distinct pages."""
    if not doc.pages or doc.pages < 3:
        return set()
    pages_by_text: dict[str, set[int]] = {}
    for b in doc.blocks:
        if b.page is None or b.kind != "paragraph":
            continue
        t = _normalize_text(b.text)
        if 3 <= len(t) <= 100:
            pages_by_text.setdefault(t.lower(), set()).add(b.page)
    threshold = max(3, int(doc.pages * 0.5))
    return {txt for txt, pgs in pages_by_text.items() if len(pgs) >= threshold}


def clean_and_deduplicate(
    docs: list[ParsedDocument],
    near_dup_threshold: float = 0.85,
) -> tuple[list[ParsedDocument], CleaningReport]:
    """Clean boilerplate and deduplicate blocks across a batch of documents."""
    report = CleaningReport(documents_in=len(docs))
    seen_exact: dict[str, tuple[str, Block]] = {}  # hash -> (doc_name, Block)
    seen_shingles: list[tuple[str, Block, set[tuple[str, ...]]]] = []
    cleaned_docs: list[ParsedDocument] = []

    for doc in docs:
        furniture = _find_repeated_page_furniture(doc)
        kept_blocks: list[Block] = []
        for b in doc.blocks:
            report.blocks_in += 1
            text = _normalize_text(b.text)
            if not text:
                report.boilerplate_removed += 1
                continue
            if b.kind == "paragraph" and (_PAGE_NUM_RE.match(text) or text.lower() in furniture):
                report.boilerplate_removed += 1
                continue

            # Headings are structural anchors; never deduplicate headings across sections.
            if b.kind == "heading":
                kept_blocks.append(Block("heading", text, level=b.level, page=b.page))
                continue

            # Exact dedup (skip very short labels < 25 chars that legitimately repeat)
            if len(text) >= 25:
                fp = _fingerprint(text)
                if fp in seen_exact:
                    kept_src, kept_block = seen_exact[fp]
                    if doc.name not in kept_block.also_in and doc.name != kept_src:
                        kept_block.also_in.append(doc.name)
                    report.exact_duplicates_removed += 1
                    report.duplicates.append(
                        DedupEntry(
                            source=doc.name,
                            kept_source=kept_src,
                            kind="exact",
                            similarity=1.0,
                            preview=text[:90],
                        )
                    )
                    continue

                # Near-duplicate dedup for prose blocks (>= 12 words)
                if b.kind == "paragraph" and len(text.split()) >= 12:
                    sh = _shingles(text)
                    matched = None
                    for prev_src, prev_block, prev_sh in seen_shingles:
                        # Cheap length-ratio prefilter
                        if len(prev_sh) == 0:
                            continue
                        ratio = min(len(sh), len(prev_sh)) / max(len(sh), len(prev_sh))
                        if ratio < near_dup_threshold:
                            continue
                        sim = _jaccard(sh, prev_sh)
                        if sim >= near_dup_threshold:
                            matched = (prev_src, prev_block, sim)
                            break
                    if matched is not None:
                        kept_src, kept_block, sim = matched
                        if doc.name not in kept_block.also_in and doc.name != kept_src:
                            kept_block.also_in.append(doc.name)
                        report.near_duplicates_removed += 1
                        report.duplicates.append(
                            DedupEntry(
                                source=doc.name,
                                kept_source=kept_src,
                                kind="near",
                                similarity=sim,
                                preview=text[:90],
                            )
                        )
                        continue
                    seen_shingles.append((doc.name, new_block := Block(b.kind, text, b.level, b.page), sh))
                    seen_exact[fp] = (doc.name, new_block)
                    kept_blocks.append(new_block)
                    continue

                new_block = Block(b.kind, text, b.level, b.page)
                seen_exact[fp] = (doc.name, new_block)
                kept_blocks.append(new_block)
            else:
                kept_blocks.append(Block(b.kind, text, b.level, b.page))

        for kb in kept_blocks:
            report.blocks_out += 1
            if kb.kind == "table":
                report.tables_preserved += 1
            elif kb.kind == "list":
                report.lists_preserved += 1

        cleaned_docs.append(
            ParsedDocument(name=doc.name, blocks=kept_blocks, pages=doc.pages, notes=list(doc.notes))
        )

    return cleaned_docs, report
