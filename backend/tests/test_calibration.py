import json
import math
from pathlib import Path

import pytest

from app.domain.calibration import Calibration, rogan_gladen, sigmoid
from app.domain.document import Band
from app.infrastructure.calibration_loader import load_calibration, parse_calibration
from app.infrastructure.models_repo import ModelRepository

ARTIFACT = {
    "version": "2026.12.0",
    "window": {"words": 380, "overlap": 40, "max_tokens": 500},
    "detectors": {
        "lm_features_gpt2": {
            "features": ["log_likelihood", "fastdetect_crit"],
            "scaler": {"mean": [-3.0, 1.0], "std": [0.5, 2.0]},
            "logistic": {"coef": [[0.5, 1.0]], "intercept": [0.25]},
        },
        "classical_tfidf": {"joblib_path": "tfidf.joblib"},
    },
    "fusion": {"detectors": ["lm_features_gpt2", "modernbert"], "coef": [2.0, 1.0],
               "intercept": -1.5},
    "operating_points": [
        {"target_fpr": 0.01, "threshold": 0.8, "sensitivity": 0.7, "specificity": 0.99,
         "n_human": 500, "n_ai": 500},
        {"target_fpr": 0.05, "threshold": 0.6, "sensitivity": 0.85, "specificity": 0.95},
    ],
}


def test_parse_full_artifact(tmp_path: Path) -> None:
    cal = parse_calibration(ARTIFACT, base_dir=tmp_path)
    assert cal.calibrated and cal.label == "2026.12.0"
    assert (cal.window.words, cal.window.overlap, cal.window.max_tokens) == (380, 40, 500)
    lm = cal.detectors["lm_features_gpt2"]
    # z = 0.25 + 0.5*(-2.0 - -3.0)/0.5 + 1.0*(3.0 - 1.0)/2.0 = 0.25 + 1 + 1 = 2.25
    p = cal.detector_probability("lm_features_gpt2", 0.0,
                                 {"log_likelihood": -2.0, "fastdetect_crit": 3.0})
    assert p == pytest.approx(sigmoid(2.25))
    assert lm.coef == (0.5, 1.0)
    assert cal.detectors["classical_tfidf"].joblib_path == str(tmp_path / "tfidf.joblib")
    # fusion: σ(−1.5 + 2·0.5 + 1·0.5) = σ(0)
    assert cal.fuse({"lm_features_gpt2": 0.5, "modernbert": 0.5}) == pytest.approx(0.5)
    assert cal.flag_threshold == 0.8 and cal.uncertain_threshold == 0.6
    assert cal.band(0.85) is Band.LIKELY_AI
    assert cal.band(0.7) is Band.UNCERTAIN
    assert cal.band(0.2) is Band.LIKELY_HUMAN
    assert cal.operating_point(0.01).sensitivity == 0.7


def test_fusion_falls_back_to_weighted_mean_when_a_detector_is_missing() -> None:
    cal = parse_calibration(ARTIFACT)
    # heuristic weight 0.25, lm weight 1 → (0.25*0.2 + 1*0.8)/1.25
    assert cal.fuse({"heuristic_baseline": 0.2, "lm_features_gpt2": 0.8}) == pytest.approx(0.68)


def test_missing_file_gives_uncalibrated_defaults(tmp_path: Path) -> None:
    cal = load_calibration(ModelRepository(models_dir=tmp_path / "nope", artifacts_dir=tmp_path))
    assert not cal.calibrated and cal.label == "uncalibrated" and cal.error is None
    op = cal.operating_point(0.01)
    assert (op.sensitivity, op.specificity) == (1.0, 1.0)


def test_newest_version_is_loaded_and_bad_files_fall_back(tmp_path: Path) -> None:
    for v in ("2026.11.0", "2026.12.0"):
        d = tmp_path / "calibration" / v
        d.mkdir(parents=True)
        (d / "calibration.json").write_text(json.dumps({**ARTIFACT, "version": v}))
    repo = ModelRepository(models_dir=tmp_path, artifacts_dir=tmp_path)
    assert load_calibration(repo).version == "2026.12.0"
    assert load_calibration(repo, "2026.11.0").version == "2026.11.0"
    (tmp_path / "calibration" / "2026.12.0" / "calibration.json").write_text('{"version": 1}')
    cal = load_calibration(repo)
    assert not cal.calibrated and cal.error and "2026.12.0" in cal.error


def test_rogan_gladen_matches_the_documented_example() -> None:
    # docs §5: specificity 99%, sensitivity 80%, observed 20% → ≈ 24%
    assert rogan_gladen(0.20, 0.80, 0.99) == pytest.approx(0.19 / 0.79)
    assert rogan_gladen(0.20, 0.80, 0.99) == pytest.approx(0.2405, abs=1e-4)
    assert rogan_gladen(0.0, 0.8, 0.9) == 0.0  # clipped
    with pytest.raises(ValueError):
        rogan_gladen(0.2, 0.5, 0.5)


def test_default_calibration_is_identity_for_rogan_gladen() -> None:
    op = Calibration.default().operating_point(0.01)
    assert rogan_gladen(0.37, op.sensitivity, op.specificity) == pytest.approx(0.37)
    assert not math.isnan(Calibration.default().flag_threshold)
