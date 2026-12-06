"""NaiveBayesDetector — adapter that wraps the legacy TF-IDF + MultinomialNB.

This is the migration seam for the existing research code in
`_legacy/ml.py` (`NaiveBayes`) and `_legacy/utils.py` (`tfidfVectorizer`).

It is a STUB until the trained artifacts (fitted `TfidfVectorizer` +
`MultinomialNB`) are exported into `backend/artifacts/`. Once present, load
them in `__init__` and implement `analyze` as:

    cleaned = legacy_clean(text)
    vec = self._vectorizer.transform([cleaned])
    proba = self._model.predict_proba(vec)[0][AI_CLASS_INDEX]
    return Signal(detector=_NAME, version=_VERSION, score=float(proba))

Keeping it behind the `Detector` port means the ensemble and API don't change
when it goes live — you just register it in api/deps.py.
"""

from __future__ import annotations

from pathlib import Path

from app.domain.models import ModelInfo, Signal

_NAME = "naive_bayes_tfidf"
_VERSION = "1.0.0"


class NaiveBayesDetector:
    def __init__(self, artifacts_dir: Path) -> None:
        self._artifacts_dir = artifacts_dir
        self._vectorizer = None  # TODO: joblib.load(artifacts_dir / "tfidf.joblib")
        self._model = None       # TODO: joblib.load(artifacts_dir / "naive_bayes.joblib")
        self._loaded = self._vectorizer is not None and self._model is not None

    def analyze(self, text: str) -> Signal:
        if not self._loaded:
            # Not yet trained/exported: abstain with zero weight so it neither
            # helps nor hurts the ensemble.
            return Signal(detector=_NAME, version=_VERSION, score=0.5, weight=0.0)
        raise NotImplementedError("Wire up TF-IDF transform + predict_proba here.")

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=_NAME,
            version=_VERSION,
            description="TF-IDF + Multinomial Naive Bayes (migrated from _legacy/ml.py).",
            loaded=self._loaded,
            status="ready" if self._loaded else "not_trained",
            detail="" if self._loaded else "no trained artifact yet; abstains",
        )
