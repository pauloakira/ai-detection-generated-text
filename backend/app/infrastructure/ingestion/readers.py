"""Per-format readers: bytes → list[Block]. All local, no network.

* TXT       — blank-line paragraphs, headings by pattern.
* Markdown  — YAML front matter, `#` headings, `>` quotes, fenced code, `$$` math,
              pipe tables, image lines and inline markup handled.
* DOCX      — python-docx; paragraph styles (Title, Heading N, Caption, Quote,
              Bibliography, TOC N) decide the block kind; tables and display
              equations are dropped; falls back to text patterns without styles.
* PDF       — pypdf text extraction in layout mode; running headers/footers and
              page numbers removed, hyphenation repaired, indented blocks treated
              as quotes/equations, headings by pattern.
"""

from __future__ import annotations

import io
import re
from collections import Counter

from app.infrastructure.ingestion.blocks import (
    CAPTION,
    CODE,
    EQUATION,
    FRONT,
    HEADING,
    PARAGRAPH,
    QUOTE,
    REFERENCE,
    TABLE,
    Block,
    heading_level,
    plain_blocks,
)


class UnsupportedFormat(ValueError):
    pass


def decode_text(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


# --- TXT ----------------------------------------------------------------------

def read_txt(data: bytes) -> list[Block]:
    text = decode_text(data).replace("\r\n", "\n")
    return plain_blocks(re.split(r"\n\s*\n", text))


# --- Markdown -------------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_MD_TABLE = re.compile(r"^\s*\|.*\|\s*$|^\s*:?-{3,}:?(\s*\|\s*:?-{3,}:?)+\s*$")
_MD_IMAGE = re.compile(r"^\s*!\[[^\]]*\]\([^)]*\)\s*$")
_MD_LIST = re.compile(r"^\s*([-*+]|\d+[.)])\s+")


def _md_inline(s: str) -> str:
    s = re.sub(r"<!--.*?-->", "", s)
    s = re.sub(r"\$[^$\n]+\$", "", s)  # inline math
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)  # links → text
    s = re.sub(r"\[\^[^\]]+\]", "", s)  # footnote refs
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = re.sub(r"(\*\*|__|\*|_|~~)(\S(?:.*?\S)?)\1", r"\2", s)
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", s).strip()


def read_markdown(data: bytes) -> list[Block]:
    lines = decode_text(data).replace("\r\n", "\n").split("\n")
    blocks: list[Block] = []
    i = 0
    if lines and lines[0].strip() in ("---", "+++"):
        fence = lines[0].strip()
        for j in range(1, len(lines)):
            if lines[j].strip() in (fence, "..."):
                blocks.append(Block(FRONT, "\n".join(lines[1:j])))
                i = j + 1
                break
    para: list[str] = []
    para_kind = PARAGRAPH

    def flush() -> None:
        nonlocal para, para_kind
        if para:
            joiner = "\n" if para_kind in (TABLE, CODE) else " "
            text = joiner.join(para)
            blocks.append(Block(para_kind, _md_inline(text) if para_kind == PARAGRAPH else text))
        para, para_kind = [], PARAGRAPH

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            flush()
            fence = stripped[:3]
            j = i + 1
            while j < len(lines) and not lines[j].strip().startswith(fence):
                j += 1
            blocks.append(Block(CODE, "\n".join(lines[i + 1:j])))
            i = j + 1
            continue
        if stripped.startswith("$$"):
            flush()
            j = i
            if not (stripped.endswith("$$") and len(stripped) > 2):
                j = i + 1
                while j < len(lines) and "$$" not in lines[j]:
                    j += 1
            blocks.append(Block(EQUATION, "\n".join(lines[i:j + 1])))
            i = j + 1
            continue
        if not stripped:
            flush()
        elif m := _MD_HEADING.match(line):
            flush()
            blocks.append(Block(HEADING, _md_inline(m.group(2)), len(m.group(1))))
        elif stripped.startswith(">"):
            if para_kind != QUOTE:
                flush()
                para_kind = QUOTE
            para.append(stripped.lstrip("> "))
        elif _MD_TABLE.match(line):
            if para_kind != TABLE:
                flush()
                para_kind = TABLE
            para.append(stripped)
        elif _MD_IMAGE.match(line):
            flush()
            blocks.append(Block(CAPTION, stripped))
        elif line.startswith(("    ", "\t")) and not para:
            blocks.append(Block(CODE, stripped))
        else:
            if para_kind != PARAGRAPH:
                flush()
            if _MD_LIST.match(line) and para:
                flush()
            para.append(_MD_LIST.sub("", line).strip())
        i += 1
    flush()
    return blocks


# --- DOCX -----------------------------------------------------------------------

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def read_docx(data: bytes) -> list[Block]:
    try:
        import docx  # python-docx
        from docx.text.paragraph import Paragraph
    except ImportError as e:  # pragma: no cover - dependency is declared
        raise UnsupportedFormat("DOCX support needs python-docx") from e

    document = docx.Document(io.BytesIO(data))
    blocks: list[Block] = []
    styled_headings = False
    for el in document.element.body.iterchildren():
        if el.tag == f"{_W}tbl":
            blocks.append(Block(TABLE, "".join(t.text or "" for t in el.iter(f"{_W}t"))))
            continue
        if el.tag != f"{_W}p":
            continue
        p = Paragraph(el, document)
        text = p.text.strip()
        has_math = el.find(f".//{_M}oMath") is not None or el.find(f".//{_M}oMathPara") is not None
        if not text:
            if has_math:
                blocks.append(Block(EQUATION, "".join(t.text or "" for t in el.iter(f"{_M}t"))))
            continue
        style = (p.style.name if p.style is not None else "") or ""
        low = style.lower()
        if low == "title" or low == "subtitle":
            blocks.append(Block(HEADING, text, 0))
        elif m := re.match(r"heading (\d)", low):
            styled_headings = True
            blocks.append(Block(HEADING, text, int(m.group(1))))
        elif low.startswith("toc") or low in ("table of figures",):
            blocks.append(Block(FRONT, text))
        elif "caption" in low:
            blocks.append(Block(CAPTION, text))
        elif "quote" in low or low == "block text":
            blocks.append(Block(QUOTE, text))
        elif low.startswith("bibliograph"):
            blocks.append(Block(REFERENCE, text))
        elif "code" in low or low in ("html preformatted", "plain text", "source"):
            blocks.append(Block(CODE, text))
        else:
            blocks.append(Block(PARAGRAPH, text))
    if not styled_headings:
        # Unstyled document: recover headings from short paragraphs by pattern.
        for b in blocks:
            if b.kind == PARAGRAPH and (lvl := heading_level(b.text)) is not None:
                b.kind, b.level = HEADING, lvl
    return blocks


# --- PDF ------------------------------------------------------------------------

_PAGE_NO = re.compile(r"^\s*(page\s+)?[\divxlc]+(\s+of\s+\d+)?\s*$", re.I)
_DIGITS = re.compile(r"\d+")


def read_pdf(data: bytes) -> list[Block]:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - dependency is declared
        raise UnsupportedFormat("PDF support needs pypdf") from e

    reader = PdfReader(io.BytesIO(data))
    pages: list[list[str]] = []
    for page in reader.pages:
        try:
            raw = page.extract_text(extraction_mode="layout") or ""
        except Exception:  # noqa: BLE001 - fall back to the plain extractor
            raw = page.extract_text() or ""
        pages.append([ln.rstrip() for ln in raw.split("\n")])

    _strip_running_lines(pages)
    lines: list[str] = []
    for pg in pages:
        # Trim blank edges per page, keep a blank line between pages.
        while pg and not pg[0].strip():
            pg.pop(0)
        while pg and not pg[-1].strip():
            pg.pop()
        if lines and pg and lines[-1] == "" and len(lines) > 1 and not _ends_sentence(lines[-2]) \
                and pg[0].strip()[:1].islower():
            lines.pop()  # paragraph continues across the page break
        lines.extend(pg)
        lines.append("")

    indents = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    margin = Counter(indents).most_common(1)[0][0] if indents else 0
    widths = sorted(len(ln.strip()) for ln in lines if ln.strip())
    full_width = widths[int(len(widths) * 0.8)] if widths else 80

    blocks: list[Block] = []
    para: list[str] = []
    indented: list[bool] = []

    def flush() -> None:
        nonlocal para, indented
        if para:
            text = _join_lines(para)
            if all(indented) and len(para) >= 1:
                kind = EQUATION if _mathy(text) or len(text.split()) <= 6 else QUOTE
                blocks.append(Block(kind, text))
            else:
                blocks.append(Block(PARAGRAPH, text))
        para, indented = [], []

    for ln in lines:
        s = ln.strip()
        if not s:
            flush()
            continue
        indent = len(ln) - len(ln.lstrip())
        lvl = heading_level(s)
        if lvl is not None and (not para or _ends_sentence(para[-1])):
            flush()
            blocks.append(Block(HEADING, s, lvl))
            continue
        is_indented = indent >= margin + 4
        if para and indented and indented[-1] != is_indented and (
            is_indented or _ends_sentence(para[-1])
        ):
            flush()
        para.append(s)
        indented.append(is_indented)
        if _ends_sentence(s) and len(s) < 0.75 * full_width:
            flush()  # short last line of a paragraph
    flush()
    return blocks


def _strip_running_lines(pages: list[list[str]]) -> None:
    """Remove page numbers and lines repeated at the top/bottom of many pages."""
    if not pages:
        return
    edge: Counter[str] = Counter()
    for pg in pages:
        content = [ln for ln in pg if ln.strip()]
        for ln in content[:2] + content[-2:]:
            edge[_DIGITS.sub("#", ln.strip().lower())] += 1
    threshold = max(3, int(0.3 * len(pages)))
    running = {k for k, v in edge.items() if v >= threshold}
    for pg in pages:
        idx = [i for i, ln in enumerate(pg) if ln.strip()]
        edges = set(idx[:2] + idx[-2:])
        for i in edges:
            key = _DIGITS.sub("#", pg[i].strip().lower())
            if key in running or _PAGE_NO.match(pg[i]):
                pg[i] = ""


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln  # repair hyphenation across the line break
        else:
            out += " " + ln
    return re.sub(r"\s+", " ", out)


def _ends_sentence(s: str) -> bool:
    return s.rstrip().endswith((".", "!", "?", ":", '."', ".'", ".)", "?\"", "!\""))


def _mathy(s: str) -> bool:
    letters = sum(c.isalpha() for c in s)
    sym = sum(c in "=+-*/^_<>≤≥∑∫√∂∞±×÷∈⊂" for c in s)
    return sym >= 2 and sym > 0.15 * max(letters, 1)


READERS = {
    ".txt": read_txt,
    ".text": read_txt,
    ".md": read_markdown,
    ".markdown": read_markdown,
    ".docx": read_docx,
    ".pdf": read_pdf,
}

__all__ = ["READERS", "UnsupportedFormat", "decode_text"]
