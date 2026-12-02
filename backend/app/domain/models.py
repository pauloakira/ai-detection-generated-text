"""Domain value objects — pure Python, no framework or ML-library imports.

These types are the vocabulary of the detection domain. They are immutable
(`frozen=True`) so results are safe to cache, log (they never carry raw text),
and pass across layers without defensive copying.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Verdict(StrEnum):
    """The classification outcome. `UNCERTAIN` is first-class, not a fallback:
    detectors generalize poorly across unseen models and are brittle to
    paraphrasing, so an honest "we don't know" is a valid answer."""

    HUMAN = "human"
    AI_GENERATED = "ai_generated"
    UNCERTAIN = "uncertain"


class Confidence(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class Signal:
    """One detector's contribution to a verdict.

    `score` is the probability the text is AI-generated, in [0, 1].
    """

    detector: str
    version: str
    score: float
    weight: float = 1.0
    # Raw per-detector features (e.g. log-likelihood, Fast-DetectGPT criterion),
    # kept as name/value pairs so the value object stays hashable and frozen.
    features: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class ModelInfo:
    """Metadata a detector advertises about itself (surfaced via GET /models)."""

    name: str
    version: str
    description: str
    loaded: bool = True
    # Lifecycle of heavy detectors that load in the background:
    # "ready" | "loading" | "not_loaded" | "unavailable" | "failed".
    status: str = "ready"
    # "cheap" detectors run on every window; "expensive" ones are cascaded.
    cost: str = "cheap"
    detail: str = ""


@dataclass(frozen=True)
class AnalysisResult:
    """The fused outcome returned to the caller."""

    verdict: Verdict
    score: float
    confidence: Confidence
    signals: tuple[Signal, ...] = field(default_factory=tuple)
    model_set_version: str = "0.0.0"
    elapsed_ms: int = 0
