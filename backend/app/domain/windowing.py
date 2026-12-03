"""Chapter-aware sliding windows, as the calibration pipeline cuts them
(research/data/pipeline/textnorm.py): 400 words, 50 overlap, no window across chapters.

A window is never shortened to a token budget. Each model truncates its own input to
`max_tokens`, as it did when the thresholds were fitted, so in token-dense (maths-heavy)
text the last words of a window may be unread by GPT-2 and ModernBERT.
"""

from __future__ import annotations

import re

from app.domain.document import Document, Window, WindowConfig

_WORD = re.compile(r"\S+")


def make_windows(doc: Document, config: WindowConfig | None = None) -> list[Window]:
    cfg = config or WindowConfig()
    if cfg.overlap >= cfg.words:
        raise ValueError("overlap must be smaller than the window size")
    windows: list[Window] = []
    for ch in doc.chapters:
        spans = [m.span() for m in _WORD.finditer(doc.text, ch.start, ch.end)]
        n = len(spans)
        if n == 0 or (n < cfg.min_words and len(doc.chapters) > 1):
            continue
        for s in _starts(n, cfg):
            e = min(s + cfg.words, n)
            start, end = spans[s][0], spans[e - 1][1]
            windows.append(Window(
                index=len(windows),
                chapter_index=ch.index,
                chapter_title=ch.title,
                start=start,
                end=end,
                # Words re-joined by single spaces: identical to the calibration
                # pipeline's window text (no paragraph breaks inside a window).
                text=" ".join(doc.text[start:end].split()),
                word_count=e - s,
            ))
    return windows


def _starts(n: int, cfg: WindowConfig) -> list[int]:
    """0, step, 2·step, … while start + words < n, then one end-anchored window."""
    if n <= cfg.words:
        return [0]
    return [*range(0, n - cfg.words, cfg.words - cfg.overlap), n - cfg.words]


_WORD_LIKE = re.compile(r"[^\W\d_]{2,}(?:['’-][^\W\d_]+)*")
# Below this share of word-like tokens a window is not prose. On the calibration corpora it
# excludes 0.05 % (test) to 0.14 % (calib) of human windows.
MIN_WORD_SHARE = 0.5


def word_share(text: str) -> float:
    tokens = text.split()
    if not tokens:
        return 0.0
    words = sum(bool(_WORD_LIKE.fullmatch(t.strip(".,;:!?()[]\"“”'’"))) for t in tokens)
    return words / len(tokens)


def is_scorable(window: Window) -> bool:
    return word_share(window.text) >= MIN_WORD_SHARE
