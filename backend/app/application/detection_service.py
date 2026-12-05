"""Application layer — orchestration facade.

`DetectionService` is the single entry point the API calls. It preprocesses the
input, runs every registered `Detector` (Strategy), fuses their signals via the
pure domain rules (Ensemble), and stamps timing + versions onto the result.

It depends only on the Domain — never on FastAPI or any concrete detector.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

from app.domain.models import AnalysisResult, ModelInfo, Signal
from app.domain.ports import Detector, fuse


class DetectionService:
    def __init__(
        self,
        detectors: Sequence[Detector] | Callable[[], Sequence[Detector]],
        model_set_version: str = "2026.12.0",
    ) -> None:
        # A callable lets detectors that finish loading in the background join later.
        self._provider = detectors if callable(detectors) else (lambda d=tuple(detectors): d)
        if not self._provider():
            raise ValueError("DetectionService requires at least one detector")
        self._model_set_version = model_set_version

    @property
    def _detectors(self) -> Sequence[Detector]:
        return self._provider()

    def analyze(self, text: str) -> AnalysisResult:
        started = time.perf_counter()

        signals: list[Signal] = []
        for detector in self._detectors:
            # A misbehaving detector must not sink the whole request; it simply
            # abstains from this verdict (fault isolation at the logic level).
            try:
                signals.append(detector.analyze(text))
            except Exception:  # noqa: BLE001 — deliberately defensive here
                continue

        verdict, score, confidence = fuse(signals)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        return AnalysisResult(
            verdict=verdict,
            score=round(score, 4),
            confidence=confidence,
            signals=tuple(signals),
            model_set_version=self._model_set_version,
            elapsed_ms=elapsed_ms,
        )

    def models(self) -> list[ModelInfo]:
        return [d.info() for d in self._detectors]
