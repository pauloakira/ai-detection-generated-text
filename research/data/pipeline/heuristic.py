"""Copy of the backend's dependency-free `heuristic_baseline` detector (read-only port of
backend/app/infrastructure/detectors/heuristic.py and preprocessing/cleaner.py on main,
2026-12-08), so research can score it on cached windows. Parity is checked in
tests/test_heuristic.py against the backend module when the backend is importable."""
from __future__ import annotations

import re
from statistics import pvariance

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENTENCE_RE = re.compile(r"[.!?]+")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENTENCE_RE.split(text)) if s]


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def heuristic(text: str) -> tuple[float, float]:
    """(score, weight) exactly as the backend Signal: weight 0.5 and score 0.5 = abstain."""
    tokens, sents = _words(text), _sentences(text)
    if len(tokens) < 20 or len(sents) < 2:
        return 0.5, 0.5
    diversity_ai = _clamp(1.0 - len(set(tokens)) / len(tokens))
    lengths = [len(_words(s)) for s in sents]
    mean_len = sum(lengths) / len(lengths)
    burstiness = pvariance(lengths) / (mean_len or 1.0)
    uniform_ai = _clamp(1.0 - min(burstiness / 6.0, 1.0))
    return round(0.5 * diversity_ai + 0.5 * uniform_ai, 4), 1.0
