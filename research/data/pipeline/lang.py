"""Cheap language screen for windows: English or not, from stopword shares.

The academic scope is English only (the user: "English only, please."). Source metadata is not
enough: some theses.fr abstracts tagged `en` are French. A window counts as English when English
stopwords are the most frequent of five languages' sets and make up at least 5 % of its words.
Windows with no recognisable stopwords (e.g. LaTeX source) count as English, so they are not
dropped on language grounds; they are rare (< 0.5 % of academic windows, nearly all AI).
"""
from __future__ import annotations

import re

STOP = {
    "en": "the of and to in is that for with as on by this are be we from which",
    "fr": "le la les des du et est une dans pour que qui sur par au aux nous cette",
    "pt": "o os da do das dos e em uma para que com por não como foi este esta",
    "es": "el los las del y en una para que con por como fue este esta se",
    "de": "der die das und ist nicht mit von zu den im für auf dem ein eine",
}
STOP = {k: set(v.split()) for k, v in STOP.items()}
MIN_SHARE = 0.05
_WORD = re.compile(r"[^\W\d_]+")


def language(text: str) -> str:
    toks = _WORD.findall(text.lower())
    n = max(len(toks), 1)
    share = {k: sum(t in s for t in toks) / n for k, s in STOP.items()}
    best = max(share, key=share.get)
    return best if share[best] >= MIN_SHARE else "?"


def is_english(text: str) -> bool:
    return language(text) in ("en", "?")
