"""Unit tests for the pure ensembling rules and the orchestration facade.

Uses fake detectors (ports over mocks) so the domain logic is tested without
loading any ML framework — fast and deterministic.
"""

from __future__ import annotations

from app.application.detection_service import DetectionService
from app.domain.models import Confidence, ModelInfo, Signal, Verdict
from app.domain.ports import fuse


class FakeDetector:
    def __init__(self, score: float, name: str = "fake", weight: float = 1.0) -> None:
        self._score = score
        self._name = name
        self._weight = weight

    def analyze(self, text: str) -> Signal:
        return Signal(detector=self._name, version="0", score=self._score, weight=self._weight)

    def info(self) -> ModelInfo:
        return ModelInfo(name=self._name, version="0", description="fake")


def test_fuse_high_scores_yield_ai_verdict() -> None:
    verdict, score, _ = fuse([Signal("a", "0", 0.9), Signal("b", "0", 0.85)])
    assert verdict is Verdict.AI_GENERATED
    assert score > 0.6


def test_fuse_low_scores_yield_human_verdict() -> None:
    verdict, _, _ = fuse([Signal("a", "0", 0.1), Signal("b", "0", 0.2)])
    assert verdict is Verdict.HUMAN


def test_fuse_midband_is_uncertain() -> None:
    verdict, _, _ = fuse([Signal("a", "0", 0.5)])
    assert verdict is Verdict.UNCERTAIN


def test_fuse_no_signals_is_low_confidence_uncertain() -> None:
    verdict, score, confidence = fuse([])
    assert verdict is Verdict.UNCERTAIN
    assert confidence is Confidence.LOW
    assert score == 0.5


def test_service_runs_all_detectors_and_reports_signals() -> None:
    service = DetectionService([FakeDetector(0.9, "a"), FakeDetector(0.8, "b")])
    result = service.analyze("some text")
    assert result.verdict is Verdict.AI_GENERATED
    assert len(result.signals) == 2


def test_service_survives_a_crashing_detector() -> None:
    class Boom:
        def analyze(self, text: str) -> Signal:
            raise RuntimeError("model exploded")

        def info(self) -> ModelInfo:
            return ModelInfo(name="boom", version="0", description="")

    service = DetectionService([Boom(), FakeDetector(0.9, "ok")])
    result = service.analyze("text")
    # The crashing detector abstains; the good one still produces a verdict.
    assert len(result.signals) == 1
    assert result.verdict is Verdict.AI_GENERATED
