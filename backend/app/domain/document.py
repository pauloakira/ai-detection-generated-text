"""Document value objects for long-document (thesis-scale) analysis.

Pure Python. Offsets are always character offsets into `Document.text`, which is
the *normalised* extracted text the UI renders; `Document.source_offsets` maps
them back to the raw extracted text when a caller needs that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class Chapter:
    """A top-level section. `start..end` covers the body (heading excluded)."""

    index: int
    title: str
    start: int
    end: int


@dataclass(frozen=True)
class Document:
    name: str
    text: str
    chapters: tuple[Chapter, ...]
    # Characters removed before analysis (references, captions, …), for the report.
    dropped: tuple[tuple[str, int], ...] = ()
    # source_offsets[i] = offset in the raw extracted text of normalised char i
    # (len == len(text) + 1, so an exclusive `end` maps too). Empty = identity.
    source_offsets: tuple[int, ...] = field(default=(), repr=False)

    def to_source(self, offset: int) -> int:
        if not self.source_offsets:
            return offset
        return self.source_offsets[min(offset, len(self.source_offsets) - 1)]


@dataclass(frozen=True)
class Window:
    """A ~400-word span scored as one unit."""

    index: int
    chapter_index: int
    chapter_title: str
    start: int
    end: int
    text: str
    word_count: int


@dataclass(frozen=True)
class WindowConfig:
    words: int = 400
    overlap: int = 50
    max_tokens: int = 512
    min_words: int = 25  # shorter chapters/remnants carry too little signal
    # 1 = textnorm.normalise; 2 = also repair_glue ("cells.The" -> "cells. The").
    normaliser_version: int = 1


class Band(StrEnum):
    """Per-window evidence band. UNCERTAIN is shown, never hidden."""

    LIKELY_AI = "likely_ai"
    UNCERTAIN = "uncertain"
    LIKELY_HUMAN = "likely_human"
    # Mostly formula/table debris rather than prose: no score, left out of percentages.
    NOT_SCORABLE = "not_scorable"


@dataclass(frozen=True)
class WindowScore:
    window: Window
    score: float  # fused AI-probability in [0, 1]
    cheap_score: float
    band: Band
    confidence: str  # low | medium | high
    stage: str  # "cheap" (cascade stopped early) | "full" (expensive detectors ran)
    signals: tuple[tuple[str, float], ...] = ()
    confidence_note: str = ""  # why `confidence` is what it is, in plain words

    @property
    def flagged(self) -> bool:
        return self.band is Band.LIKELY_AI
