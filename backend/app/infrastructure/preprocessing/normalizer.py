"""TextNormalizer — runs before every detector and before windowing.

Steps (this is the shared contract with research/data; keep them in sync):
  1. Drop format/control characters: zero-width (U+200B–U+200D, U+2060, U+FEFF),
     soft hyphen, bidi controls — everything in Unicode category Cf — and C0/C1
     controls other than newline/tab.
  2. NFKC per grapheme cluster (fullwidth, ligatures, math alphanumerics → ASCII).
  3. Odd whitespace (NBSP, U+2000–U+200A, U+202F, U+205F, U+3000, tab) → space;
     CR/CRLF, U+2028/U+2029 → newline.
  4. Typographic quotes/dashes/ellipsis → ASCII (’ → ', “ → ", – — → -, … → ...).
  5. Confusable (homoglyph) folding: Cyrillic/Greek look-alikes → Latin, but only
     inside tokens that already contain a Latin letter or consist entirely of
     look-alikes — genuine Greek/Russian words are left alone.
  6. Collapse runs of spaces, trim spaces around newlines, ≤ 2 consecutive newlines.

`normalize_with_map` also returns, for every output character, the offset of the
input character it came from (plus a final sentinel), so spans found in the
normalised text map back to the extracted text.
"""

from __future__ import annotations

import re
import unicodedata

_CONFUSABLES = {
    # Cyrillic
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "ԛ": "q", "ԝ": "w", "һ": "h", "ӏ": "l", "ү": "y",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S", "Ԁ": "D",
    # Greek
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "ι": "i", "υ": "u", "κ": "k",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
    # Latin oddities
    "ı": "i", "ȷ": "j",
}

_PUNCT = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "―": "-", "−": "-", "…": "...",
}

_SPACES = set("\t\u00a0\u1680\u202f\u205f\u3000") | {chr(c) for c in range(0x2000, 0x200B)}
_NEWLINES = {"\r", " ", " ", "\x0b", "\x0c", "\x85"}
_TOKEN = re.compile(r"\w+")


def _is_dropped(ch: str) -> bool:
    if ch == "\n":
        return False
    cat = unicodedata.category(ch)
    return cat == "Cf" or (cat == "Cc" and ch not in _NEWLINES and ch != "\t")


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    srcs: list[int] = []

    def emit(s: str, src: int) -> None:
        for c in s:
            chars.append(c)
            srcs.append(src)

    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
            i += 1
            continue  # CRLF → the LF alone
        if ch in _NEWLINES:
            emit("\n", i)
            i += 1
            continue
        if ch in _SPACES:
            emit(" ", i)
            i += 1
            continue
        if _is_dropped(ch):
            i += 1
            continue
        # Grapheme-ish cluster: base + following combining marks (dropping Cf).
        j = i + 1
        cluster = ch
        while j < n and (unicodedata.combining(text[j]) or _is_dropped(text[j])):
            if not _is_dropped(text[j]):
                cluster += text[j]
            j += 1
        out = unicodedata.normalize("NFKC", cluster)
        out = "".join(_PUNCT.get(c, c) for c in out)
        out = "".join(" " if c in _SPACES else c for c in out)
        emit(out, i)
        i = j

    folded = _fold_confusables("".join(chars))
    return _collapse(folded, srcs, len(text))


def _fold_confusables(s: str) -> str:
    out = list(s)
    for m in _TOKEN.finditer(s):
        tok = m.group()
        if not any(c in _CONFUSABLES for c in tok):
            continue
        has_latin = any("a" <= c.lower() <= "z" for c in tok)
        all_look_alike = all(c in _CONFUSABLES or c.isdigit() for c in tok)
        if has_latin or all_look_alike:
            for k, c in enumerate(tok, start=m.start()):
                if c in _CONFUSABLES:
                    out[k] = _CONFUSABLES[c]
    return "".join(out)


def _collapse(s: str, srcs: list[int], src_len: int) -> tuple[str, list[int]]:
    out: list[str] = []
    mp: list[int] = []
    newlines = 0
    pending_space: int | None = None
    for c, src in zip(s, srcs, strict=True):
        if c == " ":
            if pending_space is None and out and out[-1] != "\n":
                pending_space = src
            continue
        if c == "\n":
            pending_space = None  # trailing space before newline is dropped
            newlines += 1
            if newlines > 2 or not out:
                continue
            out.append(c)
            mp.append(src)
            continue
        if pending_space is not None:
            out.append(" ")
            mp.append(pending_space)
            pending_space = None
        newlines = 0
        out.append(c)
        mp.append(src)
    while out and out[-1] == "\n":
        out.pop()
        mp.pop()
    mp.append(src_len)
    return "".join(out), mp
