"""Text preprocessing — migrated and slimmed from _legacy/utils.py.

Kept dependency-free on purpose so the baseline detector runs without NLTK.
The heavier NLTK/gensim pipeline (stopwords, lemmatization, Word2Vec) belongs
in the detectors that actually need it, loaded lazily from artifacts.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENTENCE_RE = re.compile(r"[.!?]+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace. Non-destructive vs. the legacy
    `cleanText` (which stripped punctuation) so sentence/burstiness signals
    survive for the statistical detectors."""
    return re.sub(r"\s+", " ", text.strip().lower())


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_RE.split(text)]
    return [s for s in parts if s]
