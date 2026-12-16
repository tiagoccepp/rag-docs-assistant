"""Turn uploaded files into a list of structural blocks.

Every format is reduced to the same small vocabulary, so cleaning, dedup
and chunking never care where a block came from:

    heading    a section title (with a level 1-6)
    paragraph  running prose
    list       a whole bullet / numbered list, kept as ONE block
    table      a whole table, rendered as a Markdown table, kept as ONE block
    code       a fenced code block

Supported: .md .markdown .txt .html .htm .csv .pdf .docx
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import PurePath

SUPPORTED = (".md", ".markdown", ".txt", ".html", ".htm", ".csv", ".pdf", ".docx")


class UnsupportedFile(ValueError):
    pass


@dataclass
class Block:
    kind: str  # heading | paragraph | list | table | code
    text: str
    level: int = 0  # heading level
    page: int | None = None
    also_in: list[str] = field(default_factory=list)  # filled by dedup


@dataclass
class ParsedDocument:
    name: str
    blocks: list[Block]
    pages: int | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        for b in self.blocks:
            if b.kind == "heading" and b.level == 1:
                return b.text
        return PurePath(self.name).stem


# --------------------------------------------------------------------------
# Markdown / plain text
# --------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_BULLET = re.compile(r"^(\s*)([-*+\u2022\u25cf\u25aa]|\d{1,3}[.)])\s+(.*)$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def parse_markdown(text: str, page: int | None = None) -> list[Block]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[Block] = []
    para: list[str] = []
    i = 0

    def flush_para() -> None:
        if para:
            joined = " ".join(s.strip() for s in para).strip()
            if joined:
                blocks.append(Block("paragraph", joined, page=page))
            para.clear()

    while i < len(lines):
        line = lines[i]
        if not line.strip():
            flush_para()
            i += 1
            continue
        if _FENCE.match(line):
            flush_para()
            fence = _FENCE.match(line).group(1)  # type: ignore[union-attr]
            body = [line]
            i += 1
            while i < len(lines):
                body.append(lines[i])
                if lines[i].strip().startswith(fence):
                    i += 1
                    break
                i += 1
            blocks.append(Block("code", "\n".join(body), page=page))
            continue
        m = _HEADING.match(line)
        if m:
            flush_para()
            blocks.append(Block("heading", m.group(2).strip(), level=len(m.group(1)), page=page))
            i += 1
            continue
        if _TABLE_ROW.match(line):
            flush_para()
            rows = []
            while i < len(lines) and _TABLE_ROW.match(lines[i]):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(Block("table", "\n".join(rows), page=page))
            continue
        if _BULLET.match(line):
            flush_para()
            items: list[str] = []
            while i < len(lines) and lines[i].strip():
                bm = _BULLET.match(lines[i])
                if bm:
                    items.append(lines[i].strip())
                elif items and lines[i].startswith((" ", "\t")):
                    items[-1] += " " + lines[i].strip()  # wrapped item
                else:
                    break
                i += 1
            blocks.append(Block("list", "\n".join(items), page=page))
            continue
        para.append(line)
        i += 1
    flush_para()
    return blocks


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

class _HTMLToMarkdown(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0
        self._href: list[str] = []
        self._table: list[list[str]] | None = None
        self._cell: list[str] | None = None
        self._in_pre = False

    def _emit(self, s: str) -> None:
        if self._cell is not None:
            self._cell.append(s)
        else:
            self.out.append(s)

    def handle_starttag(self, tag, attrs):  # noqa: ANN001
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._emit("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in ("p", "div", "section", "article", "br"):
            self._emit("\n\n" if tag != "br" else "\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag in ("ul", "ol"):
            self._emit("\n")
        elif tag == "pre":
            self._in_pre = True
            self._emit("\n\n```\n")
        elif tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._table.append([])
        elif tag in ("td", "th") and self._table is not None:
            self._cell = []

    def handle_endtag(self, tag):  # noqa: ANN001
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "pre":
            self._in_pre = False
            self._emit("\n```\n\n")
        elif tag in ("td", "th") and self._cell is not None and self._table:
            self._table[-1].append(re.sub(r"\s+", " ", "".join(self._cell)).strip().replace("|", "/"))
            self._cell = None
        elif tag == "table" and self._table is not None:
            rows = [r for r in self._table if r]
            self._table = None
            if rows:
                width = max(len(r) for r in rows)
                rows = [r + [""] * (width - len(r)) for r in rows]
                md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
                md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                self.out.append("\n\n" + "\n".join(md) + "\n\n")
        elif re.fullmatch(r"h[1-6]|p|div|section|article|li", tag):
            self._emit("\n")

    def handle_data(self, data):  # noqa: ANN001
        if self._skip:
            return
        self._emit(data if self._in_pre else re.sub(r"\s+", " ", data))


def parse_html(raw: str) -> list[Block]:
    conv = _HTMLToMarkdown()
    conv.feed(raw)
    text = "".join(conv.out)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return parse_markdown(re.sub(r"\n{3,}", "\n\n", text))


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------

def parse_csv(raw: str) -> list[Block]:
    try:
        dialect = csv.Sniffer().sniff(raw[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = [r for r in csv.reader(io.StringIO(raw), dialect) if any(c.strip() for c in r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [[c.strip().replace("|", "/") for c in r] + [""] * (width - len(r)) for r in rows]
    md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return [Block("table", "\n".join(md))]


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

def parse_pdf(data: bytes) -> tuple[list[Block], int]:
    from pypdf import PdfReader  # lazy: optional at import time

    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return _pages_to_blocks(pages), len(pages)


_PAGE_LINE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-)\s*$",
    re.IGNORECASE,
)


def _pages_to_blocks(pages: list[str]) -> list[Block]:
    """Layout text -> blocks. Joins hard-wrapped lines, isolates paragraphs & page furniture."""
    blocks: list[Block] = []
    for pno, text in enumerate(pages, start=1):
        lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
        merged: list[str] = []
        for ln in lines:
            s = ln.strip()
            if not s:
                merged.append("")
                continue
            prev = merged[-1].strip() if merged else ""
            is_continuation = (
                bool(prev)
                and not _HEADING.match(prev)
                and not _PAGE_LINE_RE.match(prev)
                and not _PAGE_LINE_RE.match(s)
                and not _BULLET.match(ln)
                and not _TABLE_ROW.match(ln)
                and not prev.endswith((".", "!", "?", ":", ";"))
                and (s[0].islower() or s[0].isdigit())
            )
            if is_continuation:
                merged[-1] = merged[-1].rstrip() + " " + s
            else:
                merged.append(ln)

        # PDFs rarely emit blank lines between paragraphs; insert paragraph breaks
        # between distinct non-list, non-table lines so headers/footers and paragraphs stay atomic.
        spaced: list[str] = []
        for idx, ln in enumerate(merged):
            spaced.append(ln)
            if idx + 1 < len(merged):
                cur_s = ln.strip()
                nxt_s = merged[idx + 1].strip()
                if cur_s and nxt_s:
                    both_bullets = bool(_BULLET.match(cur_s) and _BULLET.match(nxt_s))
                    both_table = bool(_TABLE_ROW.match(cur_s) and _TABLE_ROW.match(nxt_s))
                    if not both_bullets and not both_table:
                        spaced.append("")
        blocks.extend(parse_markdown("\n".join(spaced), page=pno))
    return blocks


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------

def parse_docx(data: bytes) -> list[Block]:
    import docx  # python-docx, lazy

    document = docx.Document(io.BytesIO(data))
    blocks: list[Block] = []
    list_buf: list[str] = []

    def flush_list() -> None:
        if list_buf:
            blocks.append(Block("list", "\n".join(list_buf)))
            list_buf.clear()

    body = document.element.body
    para_by_el = {p._p: p for p in document.paragraphs}
    table_by_el = {t._tbl: t for t in document.tables}
    for el in body.iterchildren():
        if el in para_by_el:
            p = para_by_el[el]
            txt = p.text.strip()
            if not txt:
                flush_list()
                continue
            style = (p.style.name if p.style is not None else "") or ""
            hm = re.match(r"Heading (\d)", style)
            if style == "Title":
                flush_list()
                blocks.append(Block("heading", txt, level=1))
            elif hm:
                flush_list()
                blocks.append(Block("heading", txt, level=min(6, int(hm.group(1)))))
            elif "List" in style:
                list_buf.append("- " + txt)
            else:
                flush_list()
                blocks.append(Block("paragraph", txt))
        elif el in table_by_el:
            flush_list()
            rows = [
                [c.text.strip().replace("\n", " ").replace("|", "/") for c in r.cells]
                for r in table_by_el[el].rows
            ]
            rows = [r for r in rows if any(r)]
            if rows:
                width = max(len(r) for r in rows)
                rows = [r + [""] * (width - len(r)) for r in rows]
                md = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
                md += ["| " + " | ".join(r) + " |" for r in rows[1:]]
                blocks.append(Block("table", "\n".join(md)))
    flush_list()
    return blocks


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def parse_file(name: str, data: bytes) -> ParsedDocument:
    ext = PurePath(name).suffix.lower()
    if ext not in SUPPORTED:
        raise UnsupportedFile(f"{ext or 'no extension'} is not supported (use {', '.join(SUPPORTED)})")
    pages: int | None = None
    notes: list[str] = []
    if ext in (".md", ".markdown", ".txt"):
        blocks = parse_markdown(_decode(data))
    elif ext in (".html", ".htm"):
        blocks = parse_html(_decode(data))
    elif ext == ".csv":
        blocks = parse_csv(_decode(data))
    elif ext == ".pdf":
        blocks, pages = parse_pdf(data)
        if not any(b.text.strip() for b in blocks):
            notes.append("No extractable text: this looks like a scanned PDF (OCR is not enabled).")
    else:
        blocks = parse_docx(data)
    return ParsedDocument(name=PurePath(name).name, blocks=blocks, pages=pages, notes=notes)
