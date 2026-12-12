"""Tests for multi-format parsing, deduplication, table/list chunking, and auto-tuning."""

import pytest

from docrag.chunking import chunk_document, count_tokens
from docrag.cleaning import clean_and_deduplicate
from docrag.parsing import Block, ParsedDocument, UnsupportedFile, parse_file
from docrag.retrieval import HashEmbedder
from docrag.tuner import auto_tune_chunking


def test_parse_markdown_preserves_headings_lists_and_tables():
    md = (
        "# Handbook\n\n"
        "## Plans\n\n"
        "| Plan | Price |\n|---|---|\n| Team | $18 |\n\n"
        "- Rule one here\n- Rule two here\n"
    ).encode("utf-8")
    doc = parse_file("doc.md", md)
    kinds = [b.kind for b in doc.blocks]
    assert kinds == ["heading", "heading", "table", "list"]


def test_parse_csv_and_html_produce_tables():
    csv_doc = parse_file("rates.csv", b"Plan,Price,SLA\nStarter,$0,99.5%\nTeam,$18,99.9%\n")
    assert len(csv_doc.blocks) == 1 and csv_doc.blocks[0].kind == "table"
    assert "| Team | $18 | 99.9% |" in csv_doc.blocks[0].text

    html = b"<html><script>bad()</script><body><h1>Policy</h1><p>Hotel cap is $190.</p><table><tr><th>Tier</th><th>Max</th></tr><tr><td>Standard</td><td>$190</td></tr></table></body></html>"
    html_doc = parse_file("policy.html", html)
    assert any(b.kind == "table" for b in html_doc.blocks)
    assert all("bad()" not in b.text for b in html_doc.blocks)


def test_parse_unsupported_extension_raises():
    with pytest.raises(UnsupportedFile):
        parse_file("archive.zip", b"PK\x03\x04")


def test_cleaning_removes_boilerplate_exact_and_near_duplicates():
    d1 = ParsedDocument(
        name="a.md",
        pages=4,
        blocks=[
            Block("paragraph", "Confidential Footer", page=1),
            Block("paragraph", "Page 1 of 4", page=1),
            Block("paragraph", "Employees receive twenty vacation days per year accrued monthly across all regions.", page=1),
            Block("paragraph", "Confidential Footer", page=2),
            Block("paragraph", "Confidential Footer", page=3),
            Block("paragraph", "Confidential Footer", page=4),
        ],
    )
    d2 = ParsedDocument(
        name="b.md",
        blocks=[
            # Exact duplicate
            Block("paragraph", "Employees receive twenty vacation days per year accrued monthly across all regions."),
            # Near duplicate (one word changed out of 13)
            Block("paragraph", "Employees receive twenty vacation days per year accrued monthly across all offices."),
        ],
    )
    cleaned, rep = clean_and_deduplicate([d1, d2], near_dup_threshold=0.75)
    assert rep.boilerplate_removed >= 5
    assert rep.exact_duplicates_removed == 1
    assert rep.near_duplicates_removed == 1
    assert "b.md" in cleaned[0].blocks[0].also_in


def test_chunking_enforces_hard_token_ceiling_and_repeats_table_headers():
    rows = "\n".join(f"| Service-{i} | 99.9{i}% | USD {100 + i} per month | Tier-{i % 3} |" for i in range(40))
    md = (
        "# Architecture\n\n"
        "## Services Table\n\n"
        "| Service | Uptime | Cost | Tier |\n|---|---|---|---|\n" + rows + "\n\n"
        "## Long Prose\n\n"
        + " ".join(f"Sentence number {i} explains how production deployments verify health checks." for i in range(60))
    ).encode("utf-8")
    doc = parse_file("big.md", md)
    max_toks = 160
    chunks = chunk_document(doc, target_tokens=128, overlap_ratio=0.12, max_tokens=max_toks)
    assert len(chunks) > 4
    # Invariant 1: NO chunk ever exceeds max_tokens
    assert all(c.token_count <= max_toks for c in chunks)
    # Invariant 2: Every table slice repeats the header row
    table_chunks = [c for c in chunks if c.kind == "table"]
    assert len(table_chunks) >= 2
    for tc in table_chunks:
        assert "| Service | Uptime | Cost | Tier |" in tc.text


def test_auto_tuner_evaluates_candidates_and_selects_winner():
    md = (
        "# Ops Guide\n\n"
        "## Error Codes\n\n"
        "ERR-PG-503 means the Postgres connection pool is exhausted.\n\n"
        "## Travel\n\n"
        "Hotel stays are capped at USD 190 per night in standard cities.\n"
    ).encode("utf-8")
    doc = parse_file("ops.md", md)
    chunks, report = auto_tune_chunking([doc], embedder=HashEmbedder(dim=128))
    assert chunks
    assert report.probes_generated >= 2
    assert len(report.candidates) >= 2
    assert sum(1 for c in report.candidates if c.selected) == 1
    assert all(c.token_count <= 480 for c in chunks)
