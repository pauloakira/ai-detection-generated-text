"""WindowScorer — runs detectors over windows and turns signals into WindowScores.

Cheap detectors (dependency-free, ~ms) run on every window. Expensive detectors
(GPT-2 features, ModernBERT) run in batches, either on every window or only on
the ones the cheap stage is unsure about (the cascade).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.domain.calibration import Calibration, confidence_for
from app.domain.document import Window, WindowScore
from app.domain.models import Signal
from app.domain.ports import BatchDetector, Detector


@dataclass(frozen=True)
class CheapResult:
    score: float
    signals: tuple[Signal, ...]


class WindowScorer:
    def __init__(
        self,
        cheap: Sequence[Detector],
        expensive: Sequence[BatchDetector],
        calibration: Calibration,
        batch_size: int = 8,
    ) -> None:
        self.cheap = tuple(cheap)
        self.expensive = tuple(expensive)
        self.calibration = calibration
        self.batch_size = max(1, batch_size)

    @property
    def has_expensive(self) -> bool:
        return bool(self.expensive)

    @property
    def detector_names(self) -> list[str]:
        return [d.info().name for d in (*self.cheap, *self.expensive)]

    def screen(self, windows: Sequence[Window]) -> list[CheapResult]:
        out = []
        for w in windows:
            sigs = []
            for d in self.cheap:
                try:
                    sigs.append(d.analyze(w.text))
                except Exception:  # noqa: BLE001 — a broken detector abstains
                    continue
            sigs = [s for s in sigs if s.weight > 0]
            score = self.calibration.fuse({s.detector: s.score for s in sigs},
                                          {s.detector: s.weight for s in sigs})
            out.append(CheapResult(score=score, signals=tuple(sigs)))
        return out

    def unsure(self, cheap: CheapResult) -> bool:
        cal = self.calibration
        return cal.cascade_low <= cheap.score <= cal.cascade_high

    def score_expensive(self, windows: Sequence[Window]) -> list[tuple[Signal, ...]]:
        """Batched expensive signals per window (empty tuple if all detectors fail)."""
        per_window: list[list[Signal]] = [[] for _ in windows]
        for d in self.expensive:
            for i in range(0, len(windows), self.batch_size):
                chunk = windows[i:i + self.batch_size]
                try:
                    sigs = d.analyze_batch([w.text for w in chunk])
                except Exception:  # noqa: BLE001 — abstain on failure
                    continue
                for j, s in enumerate(sigs):
                    per_window[i + j].append(s)
        return [tuple(s) for s in per_window]

    def finalize(
        self, window: Window, cheap: CheapResult, expensive: Sequence[Signal] | None
    ) -> WindowScore:
        cal = self.calibration
        signals = (*cheap.signals, *(expensive or ()))
        if expensive:
            scores = {s.detector: s.score for s in signals}
            weights = {s.detector: s.weight for s in signals}
            score = cal.fuse(scores, weights)
            stage = "full"
        else:
            score = cheap.score
            stage = "cheap"
        return WindowScore(
            window=window,
            score=round(score, 4),
            cheap_score=round(cheap.score, 4),
            band=cal.band(score),
            confidence=confidence_for(score, cal.flag_threshold, [s.score for s in signals]),
            stage=stage,
            signals=tuple((s.detector, s.score) for s in signals),
        )
