"""Format-independent part of ingestion: classify blocks, drop non-prose, assemble.

Every reader (TXT, Markdown, DOCX, PDF) turns a file into a list of `Block`s.
`assemble` then keeps only authored prose: it drops front matter (title page,
contents, acknowledgements, …), reference lists, block quotes, equations,
tables, figure/table captions and code, and records chapter boundaries.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Kinds a reader may emit. Only PARAGRAPH and HEADING survive into the text.
HEADING = "heading"
PARAGRAPH = "paragraph"
QUOTE = "quote"
CAPTION = "caption"
TABLE = "table"
EQUATION = "equation"
CODE = "code"
REFERENCE = "reference"
FRONT = "front_matter"


@dataclass
class Block:
    kind: str
    text: str
    level: int = 0  # heading level (1 = chapter); 0 = document title


@dataclass(frozen=True)
class Assembled:
    text: str
    chapters: tuple[tuple[str, int, int], ...]  # (title, body start, body end)
    dropped: tuple[tuple[str, int], ...]


_FRONT_TITLES = re.compile(
    r"^(table of )?contents$|^list of (figures|tables|abbreviations|symbols|algorithms)$"
    r"|^acknowledge?ments?$|^declaration( of (originality|authorship))?$|^dedication$"
    r"|^copyright|^abbreviations$|^glossary$|^nomenclature$|^preface$|^statement of",
    re.I,
)
_REFERENCE_TITLES = re.compile(
    r"^(references?|bibliography|works cited|literature cited|reference list|sources)$", re.I
)
_KNOWN_TITLES = re.compile(
    r"^(abstract|summary|introduction|background|literature review|related work|methods?"
    r"|methodology|results|discussion|conclusions?|future work|appendix( [a-z0-9]+)?"
    r"|references|bibliography|acknowledge?ments?|contents|table of contents"
    r"|list of (figures|tables))$",
    re.I,
)
_CHAPTER_WORD = re.compile(r"^(chapter|part)\s+(\d+|[ivxlc]+)\b[.:]?\s*(.*)$", re.I)
_NUMBERED_L1 = re.compile(r"^(\d{1,2})\.?\s+([A-Z][^\n]{1,90})$")
_NUMBERED_L2 = re.compile(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})*\.?\s+\S")
_ALLCAPS = re.compile(r"^[A-Z][A-Z0-9 ,:;&'\-]{3,70}$")
_CAPTION = re.compile(
    r"^(figure|fig\.|table|listing|algorithm|chart|plate|exhibit)\s*[A-Z]?\d+([.\-]\d+)*\s*[:.\-–—]",
    re.I,
)
_EQ_NUMBER = re.compile(r"\(\d+(\.\d+)*\)\s*$")
_MATH_CHARS = set("=+−-*/^_<>≤≥≈∑∫∏√∂∞±×÷∈∉⊂⊆∀∃λμσπθαβγδεΣΔΩ|{}[]()")
_TOC_LINE = re.compile(r"(\.\s?){4,}\s*\d+\s*$|\s{3,}\d+\s*$")
_NUMERIC_TOKEN = re.compile(r"^[-+]?[\d.,%$€£]+[a-z%]{0,3}$", re.I)


def heading_level(line: str) -> int | None:
    """Guess a heading level from plain text (TXT/PDF). None = not a heading."""
    s = line.strip()
    if not s or len(s) > 100 or s.endswith((".", ",", ";")) and not _CHAPTER_WORD.match(s):
        return None
    words = s.split()
    if len(words) > 14:
        return None
    if _CHAPTER_WORD.match(s):
        return 1
    if _NUMBERED_L2.match(s):
        return 2
    m = _NUMBERED_L1.match(s)
    if m and int(m.group(1)) <= 30 and _is_title_like(m.group(2)):
        return 1
    if _KNOWN_TITLES.match(s):
        return 1
    if _ALLCAPS.match(s) and len(words) <= 8 and any(len(w) >= 4 for w in words):
        return 1
    return None


def is_known_title(line: str) -> bool:
    return bool(_KNOWN_TITLES.match(line.strip()) or _FRONT_TITLES.match(line.strip()))


def _is_title_like(s: str) -> bool:
    """Reject numbered list items ("2. Zero-mean condition: …"), formulas and contents
    lines ("11 Conclusions and future work 187") that look like numbered titles."""
    if s.rstrip().endswith(":") or _looks_numeric(s) or re.search(r"\s\d{1,4}$", s):
        return False
    if re.search(r":\s+\S+(\s+\S+){7,}", s):
        return False
    letters = sum(c.isalpha() for c in s)
    plain = sum(c.isalpha() and c.isascii() for c in s)
    odd = sum(not (c.isalnum() or c.isspace() or c in "-,:'’&()/") for c in s)
    return odd <= 1 and (letters == 0 or plain >= 0.5 * letters)


def _looks_numeric(s: str) -> bool:
    toks = s.split()
    return bool(toks) and sum(bool(_NUMERIC_TOKEN.match(t)) for t in toks) / len(toks) > 0.5


def classify_text(text: str) -> str:
    """Classify a paragraph by content alone (for formats without styles)."""
    s = text.strip()
    if _CAPTION.match(s):
        return CAPTION
    toks = s.split()
    if not toks:
        return PARAGRAPH
    if len(toks) >= 3 and _looks_numeric(s):
        return TABLE
    letters = sum(c.isalpha() for c in s)
    mathy = sum(c in _MATH_CHARS for c in s)
    words = sum(1 for t in toks if len(t) > 3 and t.isalpha())
    if (_EQ_NUMBER.search(s) and words <= 6) or (mathy >= 3 and mathy > 0.25 * max(letters, 1)):
        return EQUATION
    if _TOC_LINE.search(s) and len(toks) <= 20:
        return FRONT
    return PARAGRAPH


def assemble(blocks: list[Block]) -> Assembled:
    dropped: Counter[str] = Counter()
    blocks = _demote_document_title(blocks)
    headings = [b for b in blocks if b.kind == HEADING and b.level >= 1]
    chapter_level = min((b.level for b in headings), default=None)

    # Group into chapters: (title, [paragraph texts]); None title = before 1st chapter.
    groups: list[tuple[str | None, list[str]]] = [(None, [])]
    skip: tuple[str, int] | None = None  # (drop kind, level) of a skipped subsection
    for b in blocks:
        text = b.text.strip()
        if not text:
            continue
        if b.kind == HEADING and skip is not None and 1 <= b.level <= skip[1]:
            skip = None
        is_chapter = b.kind == HEADING and chapter_level is not None and (
            1 <= b.level <= chapter_level
        )
        if b.kind == HEADING and not is_chapter and b.level >= 1:
            # A sub-heading such as "## References" starts a dropped subsection.
            if _FRONT_TITLES.match(text):
                skip = (FRONT, b.level)
            elif _REFERENCE_TITLES.match(text):
                skip = (REFERENCE, b.level)
        if is_chapter:
            prev_title, prev_paras = groups[-1]
            bare = _CHAPTER_WORD.match(prev_title or "")
            if prev_title and not prev_paras and bare and not bare.group(3):
                groups[-1] = (f"{prev_title.rstrip('.:')}: {text}", [])  # "Chapter 1" + title
            else:
                groups.append((text, []))
        elif b.kind == HEADING:
            dropped["headings" if b.level else FRONT] += len(text)
        elif skip is not None:
            dropped[skip[0]] += len(text)
        elif b.kind == PARAGRAPH:
            kind = classify_text(text)
            if kind == PARAGRAPH:
                groups[-1][1].append(text)
            else:
                dropped[kind] += len(text)
        else:
            dropped[b.kind] += len(text)

    has_chapters = len(groups) > 1
    parts: list[str] = []
    chapters: list[tuple[str, int, int]] = []
    pos = 0
    for title, paras in groups:
        size = sum(len(p) for p in paras)
        if title is None:
            if has_chapters:
                dropped[FRONT] += size  # title page, abstract-less preamble, …
                continue
            title = "Document"
            heading = ""
        else:
            heading = title
            if _FRONT_TITLES.match(title):
                dropped[FRONT] += size
                continue
            if _REFERENCE_TITLES.match(title):
                dropped[REFERENCE] += size
                continue
        if not paras:
            continue
        if parts:
            parts.append("\n\n")
            pos += 2
        if heading:
            parts.append(heading + "\n\n")
            pos += len(heading) + 2
        body = "\n\n".join(paras)
        chapters.append((title, pos, pos + len(body)))
        parts.append(body)
        pos += len(body)
    return Assembled(
        text="".join(parts),
        chapters=tuple(chapters),
        dropped=tuple(sorted(dropped.items())),
    )


def _demote_document_title(blocks: list[Block]) -> list[Block]:
    """A lone top-level heading that opens the document (Markdown `# Title` above
    `##` chapters) is the document title, not a chapter."""
    heads = [b for b in blocks if b.kind == HEADING and b.level >= 1]
    if not heads:
        return blocks
    top = min(b.level for b in heads)
    tops = [b for b in heads if b.level == top]
    if len(tops) == 1 and any(b.level > top for b in heads) and heads[0] is tops[0]:
        tops[0].level = 0
    return blocks


def plain_blocks(paragraphs: list[str]) -> list[Block]:
    """Blocks from unstyled paragraphs: headings by pattern, quotes by marker."""
    out: list[Block] = []
    for p in paragraphs:
        s = p.strip()
        if not s:
            continue
        lines = s.splitlines()
        if len(lines) == 1 and (lvl := heading_level(s)) is not None:
            out.append(Block(HEADING, _CHAPTER_WORD.sub(_chapter_title, s), lvl))
        elif all(line.lstrip().startswith(">") for line in lines):
            out.append(Block(QUOTE, s))
        else:
            out.append(Block(PARAGRAPH, " ".join(line.strip() for line in lines)))
    return out


def _chapter_title(m: re.Match[str]) -> str:
    rest = m.group(3).strip()
    return f"{m.group(1).title()} {m.group(2)}" + (f": {rest}" if rest else "")
