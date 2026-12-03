"""Chapter-aware sliding windows (~400 words, 50-word overlap, ≤ 512 tokens).

Windows never cross a chapter boundary. The last window of a chapter is
anchored to the chapter end (so it is full-size, overlapping its neighbour more)
instead of leaving a short remnant. A window over the token budget is shrunk
word-by-word until it fits. Pure: the token counter is injected.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.domain.document import Document, Window, WindowConfig

_WORD = re.compile(r"\S+")


def approx_tokens(text: str) -> int:
    """Tokenizer-free upper-ish estimate for English BPE (≈1.35 tokens/word)."""
    words = len(_WORD.findall(text))
    return max(int(words * 1.35 + 0.5), len(text) // 4)


def make_windows(
    doc: Document,
    config: WindowConfig | None = None,
    count_tokens: Callable[[str], int] = approx_tokens,
) -> list[Window]:
    cfg = config or WindowConfig()
    if cfg.overlap >= cfg.words:
        raise ValueError("overlap must be smaller than the window size")
    windows: list[Window] = []
    chapters = doc.chapters
    for ch in chapters:
        spans = [(m.start(), m.end()) for m in _WORD.finditer(doc.text, ch.start, ch.end)]
        n = len(spans)
        if n == 0 or (n < cfg.min_words and len(chapters) > 1):
            continue
        def tokens(s: int, e: int, spans: list[tuple[int, int]] = spans) -> int:
            return count_tokens(" ".join(doc.text[spans[s][0]: spans[e - 1][1]].split()))

        for s, e in _chapter_windows(n, cfg, tokens):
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


def _chapter_windows(
    n: int, cfg: WindowConfig, tokens: Callable[[int, int], int]
) -> list[tuple[int, int]]:
    """Word-index [s, e) ranges for one chapter of n words."""
    out: list[tuple[int, int]] = []
    s = 0
    while True:
        e = min(s + cfg.words, n)
        if e == n and out:
            # Anchor the last window to the chapter end at full size, unless the
            # token budget would then leave a gap after the previous window.
            a_s, a_e = _fit(max(min(s, n - cfg.words), out[-1][0] + 1), n,
                            cfg.max_tokens, tokens, shrink_start=True)
            if a_s <= s:
                out.append((a_s, a_e))
                return out
        s, e = _fit(s, e, cfg.max_tokens, tokens, shrink_start=False)
        out.append((s, e))
        if e >= n:
            return out
        s = max(e - cfg.overlap, s + 1)


def _fit(
    s: int, e: int, max_tokens: int, tokens: Callable[[int, int], int], shrink_start: bool
) -> tuple[int, int]:
    t = tokens(s, e)
    while t > max_tokens and e - s > 1:
        keep = max(1, int((e - s) * max_tokens / t * 0.97))
        if keep >= e - s:
            keep = e - s - 1
        if shrink_start:
            s = e - keep
        else:
            e = s + keep
        t = tokens(s, e)
    return s, e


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
