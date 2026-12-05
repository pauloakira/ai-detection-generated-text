"""ClassicalTfidfDetector — the TF-IDF pipeline shipped with a calibration artifact.

Cheap (about a millisecond per window), so it screens every window. The joblib file is a
pickle: only files inside MODELS_DIR are loaded.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.domain.calibration import Calibration
from app.domain.models import ModelInfo, Signal
from app.infrastructure.detectors.torch_runtime import LoadState
from app.infrastructure.models_repo import ModelRepository

NAME = "classical_tfidf"


class ClassicalTfidfDetector:
    def __init__(self, repo: ModelRepository, calibration: Callable[[], Calibration]) -> None:
        self._repo = repo
        self._calibration = calibration
        self.state = LoadState()
        self._pipeline: Any = None

    def load(self) -> None:
        if not self.state.begin():
            return
        entry = self._calibration().detectors.get(NAME)
        if entry is None or entry.joblib_path is None:
            self.state.finish("unavailable", "no calibration provides it")
            return
        path = Path(entry.joblib_path).resolve()
        if not path.is_relative_to(self._repo.models_dir.resolve()) or not path.is_file():
            self.state.finish("unavailable", f"{path.name} not found under MODELS_DIR")
            return
        try:
            import joblib
            import sklearn  # noqa: F401 — the pickle needs it
        except ImportError:
            self.state.finish("unavailable", "scikit-learn/joblib not installed")
            return
        try:
            self._pipeline = joblib.load(path)
            self.state.finish("ready")
        except Exception as e:  # noqa: BLE001
            self.state.finish("failed", f"{type(e).__name__}: {e}")

    def ready(self) -> bool:
        return self.state.status == "ready"

    def analyze(self, text: str) -> Signal:
        p = float(self._pipeline.predict_proba([text])[0, 1])
        return Signal(detector=NAME, version=self._calibration().version, score=p)

    def info(self) -> ModelInfo:
        return ModelInfo(name=NAME, version=self._calibration().version,
                         description="TF-IDF + logistic regression from the calibration.",
                         loaded=self.ready(), status=self.state.status,
                         detail=self.state.detail)
