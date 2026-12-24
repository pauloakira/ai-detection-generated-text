"""Text normalisation and windowing — the shared contract with the backend.

The backend must reproduce this exactly (see docs/research-data_calibration.md §2):

normalise(text)
  1. Remove invisible characters: zero-width (U+200B–U+200D, U+2060–U+2064, U+FEFF),
     soft hyphen U+00AD, Mongolian vowel separator U+180E, bidi controls (U+200E, U+200F,
     U+202A–U+202E, U+2066–U+2069).
  2. Unicode NFKC.
  3. Homoglyph folding, per word (regex \w+): if a word contains a character from
     `CONFUSABLES` and either (a) also contains a Latin letter, or (b) every letter in it is
     in `CONFUSABLES`, all its confusable characters are mapped to their Latin lookalike.
     Genuine Greek/Cyrillic words with other letters (e.g. "αβγ", "Привет") are untouched.
  4. Every Unicode whitespace character becomes a plain space; runs collapse to one.

Version 2 (docs section 16.2, for models whose calibration says normaliser_version 2):
  5. repair_glue(normalise(text)): one space is inserted where two lowercase letters and
     `.`, `!` or `?` run straight into a capital letter followed by a lowercase letter
     ("cells.The" -> "cells. The"). Version 1 models are scored without it.

windows(text)
  words = normalise(text).split(" ")  (i.e. str.split() on the normalised text)
  n <= 400            -> one window, all words
  n  > 400            -> starts 0, 350, 700, ... while start + 400 < n, then one final
                         window anchored at the end: words[n-400:n]
  window text = " ".join(words[start:start+400])
  Each model truncates its own token sequence to 512 tokens (incl. special tokens).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

WINDOW_WORDS = 400
OVERLAP_WORDS = 50
MAX_TOKENS = 512

_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x180E, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063,
     0x2064, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069]
)

# Lookalike letters -> Latin. Covers the Cyrillic/Greek sets used by common homoglyph attacks
# (RAID's homoglyph attack, DetectRL character substitution) after NFKC.
CONFUSABLES: dict[str, str] = {
    # Cyrillic lower
    "а": "a", "в": "b", "с": "c", "ԁ": "d", "е": "e", "һ": "h", "і": "i", "ј": "j", "к": "k",
    "ӏ": "l", "м": "m", "п": "n", "о": "o", "р": "p", "ԛ": "q", "г": "r", "ѕ": "s", "т": "t",
    "ս": "u", "ѵ": "v", "ԝ": "w", "х": "x", "у": "y", "ɡ": "g",
    # Cyrillic upper
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "І": "I", "Ј": "J", "К": "K", "М": "M",
    "О": "O", "Р": "P", "Ѕ": "S", "Т": "T", "Х": "X", "У": "Y", "Ԝ": "W", "Ү": "Y", "Ԛ": "Q",
    # Greek lower
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "υ": "u", "ι": "i", "κ": "k", "χ": "x",
    "ε": "e", "ϲ": "c",
    # Greek upper
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X", "Ϲ": "C",
    # Armenian / misc
    "օ": "o", "ց": "g", "զ": "q", "ա": "w", "ı": "i", "ȷ": "j",
}
_CONF_TABLE = str.maketrans(CONFUSABLES)
_CONF_SET = frozenset(CONFUSABLES)
_WORD = re.compile(r"\w+", re.UNICODE)
_WS = re.compile(r"\s+", re.UNICODE)


def _is_latin(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or (
        ch.isalpha() and "LATIN" in unicodedata.name(ch, "")
    )


def fold_homoglyphs(text: str) -> str:
    def fix(m: re.Match[str]) -> str:
        w = m.group(0)
        if not any(c in _CONF_SET for c in w):
            return w
        if any(_is_latin(c) for c in w) or all(c in _CONF_SET for c in w if c.isalpha()):
            return w.translate(_CONF_TABLE)
        return w

    return _WORD.sub(fix, text)


def normalise(text: str) -> str:
    text = text.translate(_INVISIBLE)
    text = unicodedata.normalize("NFKC", text)
    text = fold_homoglyphs(text)
    return _WS.sub(" ", text).strip()


_GLUE = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z])")


def repair_glue(text: str) -> str:
    """Step 5 of normaliser version 2: a space between sentences that were glued together."""
    return _GLUE.sub(" ", text)


@dataclass(frozen=True)
class Window:
    index: int
    start_word: int
    n_words: int
    text: str


def windows(text: str, *, already_normalised: bool = False) -> list[Window]:
    norm = text if already_normalised else normalise(text)
    words = norm.split()
    n = len(words)
    if n == 0:
        return []
    if n <= WINDOW_WORDS:
        return [Window(0, 0, n, " ".join(words))]
    step = WINDOW_WORDS - OVERLAP_WORDS
    starts = list(range(0, n - WINDOW_WORDS, step))
    starts.append(n - WINDOW_WORDS)
    return [Window(i, s, WINDOW_WORDS, " ".join(words[s : s + WINDOW_WORDS]))
            for i, s in enumerate(starts)]
