"""TextNormalizer — runs before every detector and before windowing.

These steps reproduce the calibration pipeline's `normalise()`
(research/data/pipeline/textnorm.py, the shared contract with the data session),
except that line breaks are kept for display. Window text is re-joined with single
spaces (domain/windowing.py), which equals the reference output.

  1. Remove invisible characters: zero-width (U+200B–U+200D, U+2060–U+2064, U+FEFF),
     soft hyphen U+00AD, Mongolian vowel separator U+180E, bidi controls (U+200E,
     U+200F, U+202A–U+202E, U+2066–U+2069). Stray C0/C1 controls are dropped too.
  2. Unicode NFKC (per grapheme cluster, so offsets can be tracked).
  3. Homoglyph folding per word (`\\w+`): if a word contains a character from
     `CONFUSABLES` and either also contains a Latin letter, or every letter in it is
     in `CONFUSABLES`, its confusables are mapped to their Latin lookalike. Genuine
     Greek/Cyrillic words with other letters are left alone.
  4. Whitespace: every other whitespace character becomes a space and runs collapse
     to one; line breaks are kept (at most two in a row).
  5. Version 2 only (calibration `window.normaliser_version` 2): `repair_glue`, one
     space where two lowercase letters and `.`, `!` or `?` run straight into a capital
     and a lowercase letter ("cells.The" -> "cells. The"). Same regex as textnorm.py.

`normalize_with_map` also returns, for every output character, the offset of the
input character it came from (plus a final sentinel), so spans found in the
normalised text map back to the extracted text.
"""

from __future__ import annotations

import re
import unicodedata

# Copied verbatim from research/data/pipeline/textnorm.py (CONFUSABLES).
_CONFUSABLES = {
    # Cyrillic lower
    "а": "a", "в": "b", "с": "c", "ԁ": "d", "е": "e",
    "һ": "h", "і": "i", "ј": "j", "к": "k", "ӏ": "l",
    "м": "m", "п": "n", "о": "o", "р": "p", "ԛ": "q",
    "г": "r", "ѕ": "s", "т": "t", "ս": "u", "ѵ": "v",
    "ԝ": "w", "х": "x", "у": "y", "ɡ": "g",
    # Cyrillic upper
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H",
    "І": "I", "Ј": "J", "К": "K", "М": "M", "О": "O",
    "Р": "P", "Ѕ": "S", "Т": "T", "Х": "X", "У": "Y",
    "Ԝ": "W", "Ү": "Y", "Ԛ": "Q",
    # Greek lower
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t",
    "υ": "u", "ι": "i", "κ": "k", "χ": "x", "ε": "e",
    "ϲ": "c",
    # Greek upper
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "Ϲ": "C",
    # Armenian / misc
    "օ": "o", "ց": "g", "զ": "q", "ա": "w", "ı": "i",
    "ȷ": "j",
}

_INVISIBLE = frozenset(chr(c) for c in (
    0x00AD, 0x180E, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063,
    0x2064, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069,
))
_NEWLINES = frozenset({"\n", "\r", " ", " ", "\x0b", "\x0c", "\x85", "\x1c",
                       "\x1d", "\x1e"})
_TOKEN = re.compile(r"\w+")


def _is_dropped(ch: str) -> bool:
    if ch in _INVISIBLE:
        return True
    return unicodedata.category(ch) == "Cc" and not ch.isspace()


# Copied verbatim from research/data/pipeline/textnorm.py (_GLUE).
_GLUE = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z])")


def normalize(text: str, version: int = 1) -> str:
    return normalize_with_map(text, version)[0]


def normalize_with_map(text: str, version: int = 1) -> tuple[str, list[int]]:
    if version not in (1, 2):
        raise ValueError(f"unknown normaliser version {version}")
    out, mp = _normalize_v1(text)
    return _repair_glue(out, mp) if version == 2 else (out, mp)


def _repair_glue(s: str, mp: list[int]) -> tuple[str, list[int]]:
    """Insert the version-2 spaces; each maps to the source of the character after it."""
    cuts = [m.start() for m in _GLUE.finditer(s)]
    if not cuts:
        return s, mp
    out: list[str] = []
    new_mp: list[int] = []
    prev = 0
    for c in cuts:
        out.append(s[prev:c])
        new_mp.extend(mp[prev:c])
        out.append(" ")
        new_mp.append(mp[c])
        prev = c
    out.append(s[prev:])
    new_mp.extend(mp[prev:])  # includes the final sentinel
    return "".join(out), new_mp


def _normalize_v1(text: str) -> tuple[str, list[int]]:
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
        if ch.isspace():
            emit(" ", i)
            i += 1
            continue
        if _is_dropped(ch):
            i += 1
            continue
        # Grapheme-ish cluster: base + following combining marks (dropping invisibles).
        j = i + 1
        cluster = ch
        while j < n and (unicodedata.combining(text[j]) or _is_dropped(text[j])):
            if not _is_dropped(text[j]):
                cluster += text[j]
            j += 1
        out = unicodedata.normalize("NFKC", cluster)
        out = "".join(("\n" if c in _NEWLINES else " ") if c.isspace() else c for c in out)
        emit(out, i)
        i = j

    folded = _fold_confusables("".join(chars))
    return _collapse(folded, srcs, len(text))


def _is_latin(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or (
        ch.isalpha() and "LATIN" in unicodedata.name(ch, "")
    )


def _fold_confusables(s: str) -> str:
    out = list(s)
    for m in _TOKEN.finditer(s):
        tok = m.group()
        if not any(c in _CONFUSABLES for c in tok):
            continue
        has_latin = any(_is_latin(c) for c in tok)
        all_look_alike = all(c in _CONFUSABLES for c in tok if c.isalpha())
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
            pending_space = None  # trailing space before a newline is dropped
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
