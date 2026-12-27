"""DocumentAnalysisService — facade for long-document analysis.

ingest (TextExtractor port) → windows (domain) → strategy (full scan or quick
estimate) → stream of events. Depends only on ports, never on FastAPI or a
concrete model.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import Protocol

from app.application.report import Event
from app.application.scoring import WindowScorer
from app.application.strategies import (
    FullScanStrategy,
    RunContext,
    SampledEstimateStrategy,
    SamplingOptions,
)
from app.domain.calibration import Calibration
from app.domain.document import Document, Window
from app.domain.ports import BatchDetector, Detector, TextExtractor
from app.domain.windowing import make_windows

MODES = ("full", "quick")


class DetectorProvider(Protocol):
    def cheap_detectors(self) -> Sequence[Detector]: ...
    def expensive_ready(self) -> Sequence[BatchDetector]: ...
    def calibration(self) -> Calibration: ...
    def tier(self) -> str: ...


class EmptyDocument(ValueError):
    pass


class DocumentAnalysisService:
    def __init__(self, extractor: TextExtractor, provider: DetectorProvider,
                 batch_size: int = 8) -> None:
        self.extractor = extractor
        self.provider = provider
        self.batch_size = batch_size

    def prepare(self, data: bytes, filename: str) -> tuple[Document, list[Window]]:
        # The calibration says which normaliser its features were computed on.
        window = self.provider.calibration().window
        doc = self.extractor.extract(data, filename, window.normaliser_version)
        windows = make_windows(doc, window)
        if not windows:
            raise EmptyDocument("No analysable prose found in this file "
                                "(after removing references, tables, captions, …).")
        return doc, windows

    def run(
        self,
        doc: Document,
        windows: Sequence[Window],
        mode: str = "full",
        sampling: SamplingOptions | None = None,
        cascade: bool = True,
    ) -> Iterator[Event]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        # Snapshot detectors and calibration once: models finishing their load
        # mid-run must not change the rules half-way through a document.
        cheap = list(self.provider.cheap_detectors())
        expensive = list(self.provider.expensive_ready())
        calibration = self.provider.calibration()
        missing = calibration.missing_detectors([d.info().name for d in (*cheap, *expensive)])
        if missing:
            # The thresholds were fitted on the full fusion and mean nothing without it.
            fitted = set(calibration.detectors) - {d.info().name for d in expensive}
            cheap = [d for d in cheap if d.info().name not in fitted]
            calibration = replace(
                Calibration.default(error=f"{calibration.version} not applied: "
                                          f"{', '.join(missing)} not available"),
                window=calibration.window,
            )
        scorer = WindowScorer(
            cheap=cheap,
            expensive=expensive,
            calibration=calibration,
            batch_size=self.batch_size,
        )
        ctx = RunContext(tier=self.provider.tier())
        strategy = (FullScanStrategy(scorer, ctx, cascade=cascade) if mode == "full"
                    else SampledEstimateStrategy(scorer, ctx, sampling))
        yield from strategy.run(doc, windows)
