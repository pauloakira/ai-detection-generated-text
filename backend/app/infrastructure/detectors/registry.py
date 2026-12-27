"""DetectorRegistry — owns every detector instance and their background loading.

Tiers:
  * lite      — dependency-free detectors only (always available)
  * standard  — at least one heavy model (GPT-2 features / ModernBERT) is ready
While heavy models load, the app answers on Lite and `/models` says so.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence

from app.domain.calibration import Calibration
from app.domain.models import ModelInfo
from app.domain.ports import BatchDetector, Detector
from app.infrastructure.calibration_loader import load_calibration
from app.infrastructure.detectors.classical import ClassicalTfidfDetector
from app.infrastructure.detectors.encoder import EncoderDetector
from app.infrastructure.detectors.heuristic import HeuristicDetector
from app.infrastructure.detectors.lm_features import LMFeaturesDetector
from app.infrastructure.detectors.naive_bayes import NaiveBayesDetector
from app.infrastructure.models_repo import ModelRepository
from app.infrastructure.settings import Settings

log = logging.getLogger(__name__)


class DetectorRegistry:
    def __init__(self, settings: Settings, repo: ModelRepository | None = None) -> None:
        self.settings = settings
        self.repo = repo or ModelRepository(settings=settings)
        self._calibration = load_calibration(self.repo, settings.calibration_version,
                                             settings.calibration_file)
        self.cheap: list[Detector] = [
            HeuristicDetector(),
            NaiveBayesDetector(artifacts_dir=self.repo.artifacts_dir),
        ]
        self.lm = LMFeaturesDetector(self.repo, self.calibration, device=settings.device,
                                     max_tokens=self._calibration.window.max_tokens)
        self.encoder = EncoderDetector(self.repo, self.calibration, device=settings.device,
                                       model_dir_override=settings.encoder_model_dir)
        self.classical = ClassicalTfidfDetector(self.repo, self.calibration)
        self.heavy: list[LMFeaturesDetector | EncoderDetector] = [self.lm, self.encoder]
        self._thread: threading.Thread | None = None
        if not settings.load_models:
            for d in self._loadable():
                d.state.finish("unavailable", "disabled (LOAD_MODELS=0)")

    # --- calibration ----------------------------------------------------------
    def calibration(self) -> Calibration:
        return self._calibration

    def reload_calibration(self) -> Calibration:
        self._calibration = load_calibration(self.repo, self.settings.calibration_version,
                                             self.settings.calibration_file)
        return self._calibration

    def _loadable(self) -> list[ClassicalTfidfDetector | LMFeaturesDetector | EncoderDetector]:
        return [self.classical, *self.heavy]

    # --- loading ---------------------------------------------------------------
    def start_background_load(self) -> None:
        """Load heavy models in a daemon thread so startup is instant."""
        if not self.settings.load_models or self._thread is not None:
            return
        if not self.repo.available:
            for d in self._loadable():
                d.state.finish("unavailable", f"MODELS_DIR not found: {self.repo.models_dir}")
            return
        self._thread = threading.Thread(target=self.load_all, name="model-loader", daemon=True)
        self._thread.start()

    def load_all(self) -> None:
        for d in self._loadable():
            d.load()
            log.info("%s: %s (%s)", d.info().name, d.state.status, d.state.detail)

    # --- queries -----------------------------------------------------------------
    def expensive_ready(self) -> list[BatchDetector]:
        return [d for d in self.heavy if d.ready()]

    def cheap_detectors(self) -> Sequence[Detector]:
        # Detectors that abstain with zero weight (untrained stubs) are skipped.
        return [d for d in (*self.cheap, self.classical) if d.info().loaded]

    def all_detectors(self) -> list[Detector]:
        return [*self.cheap_detectors(), *self.expensive_ready()]

    def tier(self) -> str:
        return "standard" if self.expensive_ready() else "lite"

    def loading(self) -> bool:
        return any(d.state.status == "loading" or d.state.status == "not_loaded"
                   for d in self._loadable()) and self.settings.load_models and self.repo.available

    def models(self) -> list[ModelInfo]:
        return [*(d.info() for d in self.cheap), *(d.info() for d in self._loadable())]
