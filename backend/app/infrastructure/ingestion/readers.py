"""Per-format readers: bytes → list[Block]. All local, no network.

* TXT       — blank-line paragraphs, headings by pattern.
* Markdown  — YAML front matter, `#` headings, `>` quotes, fenced code, `$$` math,
              pipe tables, image lines and inline markup handled.
* DOCX      — python-docx; paragraph styles (Title, Heading N, Caption, Quote,
              Bibliography, TOC N) decide the block kind; tables and display
              equations are dropped; falls back to text patterns without styles.
* PDF       — see pdf_reader.py (fonts, positions and the PDF outline).
"""

from __future__ import annotations

import io
import re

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
from app.infrastructure.ingestion.pdf_reader import read_pdf_blocks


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

def read_pdf(data: bytes) -> list[Block]:
    try:
        return read_pdf_blocks(data)
    except ImportError as e:  # pragma: no cover - dependency is declared
        raise UnsupportedFormat("PDF support needs pypdf") from e


READERS = {
    ".txt": read_txt,
    ".text": read_txt,
    ".md": read_markdown,
    ".markdown": read_markdown,
    ".docx": read_docx,
    ".pdf": read_pdf,
}

__all__ = ["READERS", "UnsupportedFormat", "decode_text"]
