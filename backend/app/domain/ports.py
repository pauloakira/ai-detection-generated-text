"""Domain ports (interfaces) and pure ensembling rules.

`Detector` is the extensibility axis of the whole system: every detection
method — statistical, classical-ML, perplexity, transformer — implements this
Protocol and nothing else. Adding a method = writing one adapter (§4, §8 of
docs/research-software_engineer.md). No router, service, or UI change.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from app.domain.document import Document
from app.domain.models import Confidence, ModelInfo, Signal, Verdict


@runtime_checkable
class Detector(Protocol):
    """A single detection strategy. Implementations live in infrastructure."""

    def analyze(self, text: str) -> Signal:
        """Return this detector's AI-probability signal for `text`."""
        ...

    def info(self) -> ModelInfo:
        """Advertise name/version/description for GET /models."""
        ...


@runtime_checkable
class BatchDetector(Detector, Protocol):
    """A detector that scores several texts per call (one forward pass on a GPU).
    Heavy model adapters implement this; the cascade batches unsure windows."""

    def analyze_batch(self, texts: Sequence[str]) -> list[Signal]: ...

    def ready(self) -> bool:
        """True once weights are loaded and the detector can be called."""
        ...


class TextExtractor(Protocol):
    """Turns an uploaded file into a normalised `Document` (infrastructure)."""

    def extract(self, data: bytes, filename: str) -> Document: ...


class TokenCounter(Protocol):
    def __call__(self, text: str) -> int: ...


# --- Pure ensembling rules (no side effects; trivially unit-testable) ---------

# Below `LOWER`, we call it human; above `UPPER`, AI; between, uncertain.
LOWER_THRESHOLD = 0.40
UPPER_THRESHOLD = 0.60


def fuse(signals: Sequence[Signal]) -> tuple[Verdict, float, Confidence]:
    """Combine detector signals into a single (verdict, score, confidence).

    Weighted mean of per-detector scores, then a three-band decision with an
    explicit UNCERTAIN region. Confidence grows with distance from the
    uncertain band and with detector agreement.
    """
    if not signals:
        return Verdict.UNCERTAIN, 0.5, Confidence.LOW

    total_weight = sum(s.weight for s in signals) or 1.0
    score = sum(s.score * s.weight for s in signals) / total_weight

    if score >= UPPER_THRESHOLD:
        verdict = Verdict.AI_GENERATED
    elif score <= LOWER_THRESHOLD:
        verdict = Verdict.HUMAN
    else:
        verdict = Verdict.UNCERTAIN

    confidence = _confidence(score, signals)
    return verdict, score, confidence


def _confidence(score: float, signals: Sequence[Signal]) -> Confidence:
    # Distance from the 0.5 decision midpoint: further out = more confident.
    margin = abs(score - 0.5)
    # Disagreement penalty: wide spread between detectors lowers confidence.
    spread = max(s.score for s in signals) - min(s.score for s in signals)

    if margin >= 0.30 and spread <= 0.25:
        return Confidence.HIGH
    if margin >= 0.15:
        return Confidence.MEDIUM
    return Confidence.LOW
