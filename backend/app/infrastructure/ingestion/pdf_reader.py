"""PDF → blocks, using the fonts and positions in the text layer.

Plain characters are not enough for PDFs: LaTeX maths fonts often map `=` to `“` or `∈` to
`P`, so maths is recognised by *font*, not by character. Chapters come from the PDF outline
(bookmarks) when there is one; otherwise from heading patterns on visually emphasised lines.

Known limits: footnotes and figure labels stay in the text; a block quote is only dropped
when it is at least three lines long and inset on both sides.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from typing import Any

from app.infrastructure.ingestion.blocks import (
    CODE,
    EQUATION,
    FRONT,
    HEADING,
    PARAGRAPH,
    QUOTE,
    Block,
    heading_level,
    is_known_title,
)

_MATH_FONT = re.compile(
    r"^(CMMI|CMSY|CMEX|CMMIB|CMBSY|MSAM|MSBM|EUFM|EUSM|EURM|TeX-math|txmi|txsy|txex|pxmi|pxsy"
    r"|pxex|rtxmi|MathJax|Symbol|stmary|wasy|LMMath|NewCMMath)|Math|Symbol", re.I
)
_CMR = re.compile(r"^(CMR|CMBX)\d", re.I)
_MONO = re.compile(r"Mono|Mon[LB]-|Courier|CMTT|SFTT|Consol|Menlo", re.I)
_BOLD = re.compile(r"Bold|Black|CMBX|SFBX|-B$|Medi", re.I)
_PAGE_NO = re.compile(r"^\s*(page\s+)?[\divxlc]+(\s+of\s+\d+)?\s*$", re.I)
_EQ_NUMBER = re.compile(r"\([A-Z]?\d*(\.?\d+)+\)\s*$")
_LIST_ITEM = re.compile(r"^([-•·∙*]|\(?[\divx]+[.)])\s*", re.I)
_LABEL = re.compile(r"^(chapter|appendix|part)\s+([A-Z]|\d+|[ivxlc]+)\.?$", re.I)
_DIGITS = re.compile(r"\d+")
# TeX "mathabx" glyphs as they come out of the text layer.
_MATHABX = str.maketrans({
    "“": "=", "P": "∈", "p": "(", "q": ")", "´": "−", "`": "+", "ď": "≤", "ě": "≥", "ÿ": "∑",
    "B": "∂", "Ă": "⊂", "ż": "∫", "ˆ": "×", "¨": "·", "‰": "≠", "«": "≈", "˘": "±", "Ñ": "→",
    "X": "∩", "Y": "∪", "r": "[", "s": "]", "t": "{", "u": "}", "@": "∀", "˚": "∗",
    "{": "/", "ă": "<", "ą": ">",
})


@dataclass
class Line:
    page: int
    x: float
    y: float
    text: str = ""
    size: float = 0.0
    chars: Counter[str] = field(default_factory=Counter)  # "math" | "mono" | "bold" | "text"
    sizes: Counter[float] = field(default_factory=Counter)

    @property
    def stripped(self) -> str:
        return re.sub(r"\s+", " ", self.text).strip()

    def share(self, kind: str) -> float:
        total = sum(self.chars.values())
        return self.chars[kind] / total if total else 0.0


def read_pdf_blocks(data: bytes) -> list[Block]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [_page_lines(page, i) for i, page in enumerate(reader.pages)]
    _strip_running_lines(pages)
    lines = [ln for pg in pages for ln in pg if ln.stripped]
    _reclassify_cmr(lines)
    if not lines:
        return []
    sizes: Counter[float] = Counter()
    for ln in lines:
        sizes.update(ln.sizes)
    body = sizes.most_common(1)[0][0]
    headings = _outline_headings(reader, lines) or _pattern_headings(lines, body)
    return _to_blocks(lines, headings, body)


# --- lines -----------------------------------------------------------------------

def _page_lines(page: Any, number: int) -> list[Line]:
    out: list[Line] = []

    def visit(text: str, cm: list[float], tm: list[float], font: Any, size: float) -> None:
        if not text.strip():
            if out and text and not out[-1].text.endswith(" "):
                out[-1].text += " "
            return
        x = tm[4] * cm[0] + cm[4]
        y = tm[5] * cm[3] + cm[5]
        pt = round(abs(size * (tm[0] or tm[1] or 1.0)), 1)
        name = str((font or {}).get("/BaseFont", "")).lstrip("/").split("+")[-1]
        last = out[-1] if out else None
        # Sub/superscripts are smaller and sit within about half a line of the baseline.
        near = last is not None and abs(last.y - y) <= (
            0.55 * last.size if pt < 0.9 * last.size or pt > 1.1 * last.size else 1.5
        )
        if last is None or not near:
            last = Line(number, x, y, size=pt)
            out.append(last)
        elif pt > last.size:
            last.y, last.size = y, pt
        last.x = min(last.x, x) if x < last.x else last.x
        if name.startswith("TeX-math"):
            text = text.translate(_MATHABX)
        last.text += text.replace("\n", " ")
        n = sum(not c.isspace() for c in text)
        if _MATH_FONT.search(name):
            kind = "math"
        elif _CMR.match(name):
            kind = "cmr_bold" if name.upper().startswith("CMBX") else "cmr"
        elif _MONO.search(name):
            kind = "mono"
        elif _BOLD.search(name):
            kind = "bold"
        else:
            kind = "text"
        last.chars[kind] += n
        last.sizes[pt] += n

    page.extract_text(visitor_text=visit)
    return out


def _reclassify_cmr(lines: list[Line]) -> None:
    """Computer Modern Roman is body text in some papers, maths digits in others."""
    total = sum(sum(ln.chars.values()) for ln in lines) or 1
    is_body = sum(ln.chars["cmr"] for ln in lines) / total > 0.3
    for ln in lines:
        ln.chars["text" if is_body else "math"] += ln.chars.pop("cmr", 0)
        ln.chars["bold" if is_body else "math"] += ln.chars.pop("cmr_bold", 0)


def _strip_running_lines(pages: list[list[Line]]) -> None:
    """Remove page numbers and lines repeated at the top/bottom of many pages."""
    edge: Counter[str] = Counter()

    def edges(pg: list[Line]) -> list[Line]:
        content = sorted((ln for ln in pg if ln.stripped), key=lambda ln: -ln.y)
        return content if len(content) <= 4 else content[:2] + content[-2:]

    for pg in pages:
        edge.update({_DIGITS.sub("#", ln.stripped.lower()) for ln in edges(pg)})
    threshold = max(3, int(0.3 * len(pages)))
    for pg in pages:
        for ln in edges(pg):
            key = _DIGITS.sub("#", ln.stripped.lower())
            if _PAGE_NO.match(ln.stripped) or (edge[key] >= threshold and len(key) < 100):
                ln.text = ""


# --- headings --------------------------------------------------------------------

def _alnum(s: str) -> str:
    return re.sub(r"[\W_]+", "", s).lower()


def _outline_headings(reader: Any, lines: list[Line]) -> dict[int, Block | None]:
    """{line index: heading block}, None for further lines of the same heading."""
    try:
        outline = reader.outline
    except Exception:  # noqa: BLE001 - a broken outline is the same as none
        return {}
    flat: list[tuple[int, Any]] = []

    def walk(items: list[Any], level: int) -> None:
        for it in items:
            if isinstance(it, list):
                walk(it, level + 1)
            else:
                flat.append((level, it))

    walk(outline, 1)
    top = 1 if sum(lvl == 1 for lvl, _ in flat) > 1 else 2  # a lone root is the doc title
    entries = [(lvl - top + 1, it) for lvl, it in flat if lvl >= top]
    if sum(lvl == 1 for lvl, _ in entries) < 2:
        return {}
    first_on: dict[int, list[int]] = {}
    for i, ln in enumerate(lines):
        first_on.setdefault(ln.page, []).append(i)
    marks: dict[int, Block | None] = {}
    for lvl, it in entries:
        try:
            page = reader.get_destination_page_number(it)
        except Exception:  # noqa: BLE001
            continue
        title = str(it.title).strip()
        hit = _find_title([i for p in (page, page + 1) if page is not None and page >= 0
                           for i in first_on.get(p, [])],
                          lines, _alnum(title), marks)
        if hit is None:
            continue
        start, stop = hit
        label = _LABEL.match(lines[start].stripped)  # "Chapter 3" printed above the title
        if label and lvl == 1:
            title = f"{label.group(0).title()}: {title}"
        marks[start] = Block(HEADING, title, lvl)
        for i in range(start + 1, stop):
            marks[i] = None
    return marks if any(b and b.level == 1 for b in marks.values()) else {}


def _find_title(candidates: list[int], lines: list[Line], want: str,
                taken: dict[int, Block | None]) -> tuple[int, int] | None:
    for i in candidates:
        if i in taken:
            continue
        got = ""
        for j in range(i, min(i + 4, len(lines))):
            got += _alnum(lines[j].stripped)
            # The printed line may carry a number the outline title lacks ("3.1 Title").
            if want and got.endswith(want) and len(got) - len(want) <= 12:
                prefix = got[: len(got) - len(want)]
                if re.fullmatch(r"(chapter|appendix)?[a-z]?\d*", prefix):
                    return i, j + 1
            if len(got) > len(want) + 12:
                break
    return None


def _emphasised(ln: Line, body: float) -> bool:
    return ln.size >= 1.1 * body or ln.share("bold") > 0.6


def _pattern_headings(lines: list[Line], body: float) -> dict[int, Block | None]:
    found: dict[int, tuple[Block, bool]] = {}
    in_contents = False
    for i, ln in enumerate(lines):
        s = ln.stripped
        lvl = heading_level(s)
        if lvl is None or ln.share("math") > 0.3:
            continue
        if re.fullmatch(r"(table of )?contents|list of \w+", s, re.I):
            in_contents = True
        elif in_contents and re.search(r"\s(\d+|[ivxlc]+)$", s):
            continue
        else:
            in_contents = False
        found[i] = (Block(HEADING, s, lvl), _emphasised(ln, body))
    # If the document marks headings visually, body-styled look-alikes are not headings.
    strict = any(e for b, e in found.values() if b.level == 1)
    return {i: b for i, (b, e) in found.items() if e or not strict}


# --- blocks ----------------------------------------------------------------------

def _to_blocks(lines: list[Line], headings: dict[int, Block | None], body: float) -> list[Block]:
    first = min((i for i, b in headings.items() if b and b.level == 1), default=0)
    margins: dict[int, float] = {}
    for page in {ln.page for ln in lines}:
        xs = Counter(round(ln.x) for ln in lines if ln.page == page and ln.share("math") < 0.5)
        margins[page] = float(xs.most_common(1)[0][0]) if xs else 0.0
    widths = sorted(len(ln.stripped) for ln in lines)
    full = widths[int(len(widths) * 0.8)]

    blocks: list[Block] = []
    para: list[Line] = []

    def flush() -> None:
        if para:
            kind = QUOTE if _is_block_quote(para, margins, full) else PARAGRAPH
            blocks.append(Block(kind, _join([ln.stripped for ln in para])))
            para.clear()

    for i, ln in enumerate(lines):
        s = ln.stripped
        if i in headings:
            flush()
            if (head := headings[i]) is not None:
                blocks.append(head)
            continue
        if i < first and _emphasised(ln, body) and is_known_title(s):
            flush()  # "Abstract", "Contents", … printed before the first bookmark
            blocks.append(Block(HEADING, s, 1))
            continue
        if ln.share("mono") > 0.6:
            flush()
            blocks.append(Block(CODE, s))
            continue
        if _is_equation(ln):
            flush()
            blocks.append(Block(EQUATION, s))
            continue
        if _is_toc(s):
            flush()
            blocks.append(Block(FRONT, s))
            continue
        if ln.size >= 1.1 * body and len(s.split()) <= 14:
            flush()
            blocks.append(Block(HEADING, s, 2))
            continue
        if para:
            prev = para[-1]
            indented = ln.x >= margins[ln.page] + 8
            was = prev.x >= margins[prev.page] + 8
            gap = prev.y - ln.y if prev.page == ln.page else 0.0
            if (
                (indented and not was)
                or (indented and _LIST_ITEM.match(s))
                or (was and not indented and len(para) >= 2)
                or gap > 2.2 * body
                or abs(ln.size - prev.size) > 0.5
                or (_ends_sentence(prev.stripped) and len(prev.stripped) < 0.75 * full)
            ):
                flush()
        para.append(ln)
    flush()
    return blocks


def _is_equation(ln: Line) -> bool:
    if ln.share("math") > 0.5:
        return True
    words = [w for w in ln.stripped.split() if len(w) > 3 and w.isalpha()]
    return bool(_EQ_NUMBER.search(ln.stripped)) and ln.share("math") > 0.2 and len(words) <= 6


def _is_toc(s: str) -> bool:
    return bool(re.search(r"(\.\s?){4,}\s*(\d+|[ivxlc]+)\s*$", s))


def _is_block_quote(para: list[Line], margins: dict[int, float], full: int) -> bool:
    """Inset on the left and on the right for three or more lines; list items excluded."""
    if len(para) < 3 or _LIST_ITEM.match(para[0].stripped):
        return False
    if any(ln.x < margins[ln.page] + 12 for ln in para):
        return False
    return median(len(ln.stripped) for ln in para[:-1]) <= 0.9 * full


def _join(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        if not out:
            out = ln
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out += " " + ln
    return re.sub(r"\s+", " ", out)


def _ends_sentence(s: str) -> bool:
    return s.rstrip().endswith((".", "!", "?", ":", '."', ".)", '?"', '!"'))
