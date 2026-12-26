"""Calibration — turns raw detector outputs into probabilities and bands.

Mirrors the `calibration.json` contract produced by the research/data pipeline
(see docs/research-detection_methods.md §5 and the loader in
infrastructure/calibration_loader.py). Pure maths only; no file IO here.

Until a calibration artifact exists, `Calibration.default()` is used. It is
marked `calibrated=False` and every report built on it says "uncalibrated":
its thresholds are hand-set, not fitted, and it applies no Rogan–Gladen
correction (sensitivity = specificity = 1 is the identity).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from app.domain.document import Band, WindowConfig


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@dataclass(frozen=True)
class DetectorCalibration:
    """Standard-scaled logistic regression over a detector's named features."""

    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    coef: tuple[float, ...]
    intercept: float
    joblib_path: str | None = None  # TF-IDF pipelines ship as a joblib file instead
    # Weights the features were fitted on. `model_sha256` set means `model` is a folder
    # relative to MODELS_DIR (a local fine-tune), not a Hugging Face id.
    model: str | None = None
    model_sha256: str | None = None
    # Classifier head: number of labels and which ones accuse (None = binary, label 1).
    num_labels: int | None = None
    ai_classes: tuple[int, ...] | None = None

    def probability(self, features: Mapping[str, float]) -> float:
        z = self.intercept
        for name, mu, sd, c in zip(
            self.feature_names, self.mean, self.std, self.coef, strict=True
        ):
            x = features[name]
            z += c * (x - mu) / (sd if sd else 1.0)
        return sigmoid(z)


@dataclass(frozen=True)
class FusionCalibration:
    """Logistic fusion over per-detector probabilities: σ(b + Σ wᵢ·pᵢ)."""

    detectors: tuple[str, ...]
    coef: tuple[float, ...]
    intercept: float

    def covers(self, scores: Mapping[str, float]) -> bool:
        return all(d in scores for d in self.detectors)

    def probability(self, scores: Mapping[str, float]) -> float:
        z = self.intercept + sum(
            c * scores[d] for d, c in zip(self.detectors, self.coef, strict=True)
        )
        return sigmoid(z)


@dataclass(frozen=True)
class OperatingPoint:
    target_fpr: float
    threshold: float
    sensitivity: float
    specificity: float
    n_human: int = 0
    n_ai: int = 0


# Default (uncalibrated) per-detector weights for the weighted-mean fallback.
# The dependency-free heuristic is weak evidence, so it counts a quarter.
_DEFAULT_WEIGHTS = {"heuristic_baseline": 0.25}

# Hand-set defaults, NOT fitted: one logistic per detector on a single feature,
# with centres chosen by eye on one demo document (2026-12-01), from mean scores
# rather than measured feature means. Any accuracy seen on that document is in-sample.
# On 6,437 held-out human academic windows they flag 16 % (data session, 2026-12-02),
# so "uncalibrated" results must not be read as evidence.
_DEFAULT_DETECTORS: dict[str, DetectorCalibration] = {
    "lm_features_gpt2": DetectorCalibration(
        feature_names=("fastdetect_crit",), mean=(2.3,), std=(1.0,), coef=(1.6,), intercept=0.0,
    ),
    "modernbert": DetectorCalibration(
        feature_names=("logit",), mean=(2.4,), std=(1.0,), coef=(1.0,), intercept=0.0,
    ),
}


@dataclass(frozen=True)
class Calibration:
    version: str
    calibrated: bool
    window: WindowConfig = field(default_factory=WindowConfig)
    detectors: Mapping[str, DetectorCalibration] = field(default_factory=dict)
    fusion: FusionCalibration | None = None
    operating_points: tuple[OperatingPoint, ...] = ()
    # Cascade: a cheap score inside [low, high] is "unsure" → expensive detectors run.
    # The default [0, 1] runs them everywhere: only a calibrated cheap screen may
    # be trusted to skip windows (the uncalibrated heuristic misses AI text).
    cascade_low: float = 0.0
    cascade_high: float = 1.0
    cascade_detector: str | None = None  # whose score the band applies to (None = fused cheap)
    error: str | None = None  # why a present artifact was rejected, if it was

    @staticmethod
    def default(error: str | None = None) -> Calibration:
        return Calibration(
            version="uncalibrated",
            calibrated=False,
            detectors=dict(_DEFAULT_DETECTORS),
            operating_points=(
                # Thresholds mirror the domain's 0.40/0.60 bands. Sensitivity and
                # specificity of 1.0 make Rogan–Gladen the identity (no correction).
                OperatingPoint(target_fpr=0.01, threshold=0.60, sensitivity=1.0, specificity=1.0),
                OperatingPoint(target_fpr=0.05, threshold=0.40, sensitivity=1.0, specificity=1.0),
            ),
            error=error,
        )

    def missing_detectors(self, available: Sequence[str]) -> tuple[str, ...]:
        """Detectors the fitted fusion needs but that cannot run right now."""
        if not self.calibrated or self.fusion is None:
            return ()
        return tuple(d for d in self.fusion.detectors if d not in available)

    @property
    def cascade_enabled(self) -> bool:
        return self.cascade_low > 0.0 or self.cascade_high < 1.0

    @property
    def label(self) -> str:
        return self.version if self.calibrated else "uncalibrated"

    # --- operating points -------------------------------------------------
    def operating_point(self, target_fpr: float = 0.01) -> OperatingPoint:
        if not self.operating_points:
            return OperatingPoint(target_fpr, 0.6, 1.0, 1.0)
        return min(self.operating_points, key=lambda o: abs(o.target_fpr - target_fpr))

    @property
    def flag_threshold(self) -> float:
        """Score at or above which a window is 'likely AI' (strictest FPR point)."""
        return self.operating_point(min(o.target_fpr for o in self.operating_points)
                                    if self.operating_points else 0.01).threshold

    @property
    def uncertain_threshold(self) -> float:
        """Lower edge of the uncertain band (the loosest FPR point's threshold)."""
        if len(self.operating_points) < 2:
            return min(0.4, self.flag_threshold)
        loose = max(self.operating_points, key=lambda o: o.target_fpr)
        return min(loose.threshold, self.flag_threshold)

    def band(self, score: float) -> Band:
        if score >= self.flag_threshold:
            return Band.LIKELY_AI
        if score >= self.uncertain_threshold:
            return Band.UNCERTAIN
        return Band.LIKELY_HUMAN

    # --- scoring ----------------------------------------------------------
    def detector_probability(
        self, detector: str, raw_score: float, features: Mapping[str, float]
    ) -> float:
        """Map a detector's raw output to P(AI). Falls back to the raw score when
        the detector has no calibration entry or the features don't match."""
        cal = self.detectors.get(detector)
        if cal is None or cal.joblib_path is not None:
            return raw_score
        try:
            return cal.probability(features)
        except KeyError:
            return raw_score

    def fuse(
        self, scores: Mapping[str, float], weights: Mapping[str, float] | None = None
    ) -> float:
        """Fused P(AI) over the detectors that produced a score."""
        if not scores:
            return 0.5
        if self.fusion is not None and self.fusion.covers(scores):
            return self.fusion.probability(scores)
        # A signal's own weight (e.g. 0.5 for "too little text") scales the detector's
        # default weight; it does not replace it.
        w = {d: _DEFAULT_WEIGHTS.get(d, 1.0) * (weights or {}).get(d, 1.0) for d in scores}
        total = sum(w.values()) or 1.0
        return sum(s * w[d] for d, s in scores.items()) / total


def rogan_gladen(observed: float, sensitivity: float, specificity: float) -> float:
    """Correct an apparent prevalence for detector error, clipped to [0, 1].

    true = (observed + specificity − 1) / (sensitivity + specificity − 1)
    """
    youden = sensitivity + specificity - 1.0
    if youden <= 0:
        raise ValueError("Rogan–Gladen needs sensitivity + specificity > 1")
    return min(1.0, max(0.0, (observed + specificity - 1.0) / youden))


LEANS_AI = 0.5  # a detector's own probability at or above this "leans AI" (wording only)


def _pct(x: float) -> str:
    return f"{x:.0%}"


def confidence_reason(score: float, threshold: float,
                      signals: Sequence[tuple[str, float]]) -> str:
    """Plain-language reason for the label `confidence_for` gives (same inputs, same cuts).

    A high score can still be "low confidence": the label measures distance to the
    flag threshold and agreement between detectors, not how high the score is.
    """
    margin = abs(score - threshold)
    scores = [v for _, v in signals]
    spread = (max(scores) - min(scores)) if len(scores) > 1 else 0.0
    parts = []
    if margin < 0.12:
        parts.append(f"score {_pct(score)} is within 12 points of the flag threshold "
                     f"({_pct(threshold)})")
    if spread > 0.3:
        hi = sorted((s for s in signals if s[1] >= LEANS_AI), key=lambda s: -s[1])
        lo = sorted((s for s in signals if s[1] < LEANS_AI), key=lambda s: -s[1])
        if hi and lo:
            parts.append("detectors disagree: " + ", ".join(f"{n} {_pct(v)}" for n, v in hi)
                         + " lean AI; " + ", ".join(f"{n} {_pct(v)}" for n, v in lo)
                         + " lean human")
        else:
            top, low = max(signals, key=lambda s: s[1]), min(signals, key=lambda s: s[1])
            parts.append(f"detectors differ widely ({top[0]} {_pct(top[1])}, "
                         f"{low[0]} {_pct(low[1])})")
    if not parts:
        if margin >= 0.25:
            return "score is far from the flag threshold and the detectors agree"
        return (f"score {_pct(score)} is 12–25 points from the flag threshold "
                f"({_pct(threshold)})")
    return "; ".join(parts)


def confidence_for(score: float, threshold: float, detector_scores: Sequence[float]) -> str:
    """low/medium/high from distance to the flag threshold and detector agreement."""
    margin = abs(score - threshold)
    spread = (max(detector_scores) - min(detector_scores)) if len(detector_scores) > 1 else 0.0
    if margin >= 0.25 and spread <= 0.3:
        return "high"
    if margin >= 0.12:
        return "medium"
    return "low"
