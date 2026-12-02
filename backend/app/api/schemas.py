"""API DTOs — the versioned wire contract (§7 of the architecture doc).

Pydantic models validate input and auto-generate the OpenAPI schema. They are
distinct from Domain value objects: the domain stays transport-agnostic, and
these can evolve for HTTP concerns without leaking framework types inward.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.models import AnalysisResult


class AnalyzeOptions(BaseModel):
    detectors: list[str] | None = Field(
        default=None,
        description="Optional subset of detector names to run; None = all.",
    )


class AnalyzeRequest(BaseModel):
    # Text is always in the body, never a query string (privacy, §14).
    text: str = Field(min_length=1, max_length=100_000)
    options: AnalyzeOptions = Field(default_factory=AnalyzeOptions)


class SignalOut(BaseModel):
    detector: str
    version: str
    score: float


class VerdictOut(BaseModel):
    verdict: str
    score: float
    confidence: str
    signals: list[SignalOut]
    model_set_version: str
    elapsed_ms: int

    @classmethod
    def from_domain(cls, result: AnalysisResult) -> VerdictOut:
        return cls(
            verdict=result.verdict.value,
            score=result.score,
            confidence=result.confidence.value,
            signals=[
                SignalOut(detector=s.detector, version=s.version, score=s.score)
                for s in result.signals
            ],
            model_set_version=result.model_set_version,
            elapsed_ms=result.elapsed_ms,
        )


class ModelOut(BaseModel):
    name: str
    version: str
    description: str
    loaded: bool
    status: str = "ready"  # ready | loading | not_loaded | unavailable | failed
    cost: str = "cheap"  # cheap (every window) | expensive (cascaded)
    detail: str = ""


class CalibrationOut(BaseModel):
    version: str
    calibrated: bool
    error: str | None = None


class SystemStatusOut(BaseModel):
    tier: str  # lite | standard
    loading: bool  # heavy models still loading in the background
    models_dir: str
    models_dir_available: bool
    device: str
    calibration: CalibrationOut
    models: list[ModelOut]
