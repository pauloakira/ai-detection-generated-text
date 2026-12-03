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
    # The newest *valid* version is used, and the rejected one is reported.
    assert cal.version == "2026.11.0" and cal.error and "2026.12.0" in cal.error
    (tmp_path / "calibration" / "2026.11.0" / "calibration.json").write_text("{")
    assert not load_calibration(repo).calibrated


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


def _write(tmp_path: Path, name: str, **over) -> None:
    d = tmp_path / "calibration" / name
    d.mkdir(parents=True)
    (d / "calibration.json").write_text(json.dumps({**ARTIFACT, "version": name, **over}))


def test_newest_valid_version_wins_by_creation_time_not_name(tmp_path: Path) -> None:
    _write(tmp_path, "pre-localgen", created="2026-12-02T02:34:06+00:00")
    _write(tmp_path, "2026.12.0", created="2026-12-03T00:00:00+00:00")
    _write(tmp_path, "broken", created="2026-12-09T00:00:00+00:00", operating_points=[])
    cal = load_calibration(ModelRepository(models_dir=tmp_path, artifacts_dir=tmp_path))
    assert cal.version == "2026.12.0" and cal.calibrated
    assert "broken" in (cal.error or "")


def test_data_pipeline_layout_flat_coef_and_cascade_detector() -> None:
    cal = parse_calibration({**ARTIFACT, "detectors": {"modernbert": {
        "features": ["logit"], "scaler": {"mean": [2.0], "std": [2.0]},
        "coef": [1.0], "intercept": 0.5}},
        "cascade": {"detector": "classical_tfidf", "low": 0.2, "high": 0.9}})
    assert cal.detector_probability("modernbert", 0.0, {"logit": 4.0}) == sigmoid(1.5)
    assert (cal.cascade_detector, cal.cascade_low, cal.cascade_high) == (
        "classical_tfidf", 0.2, 0.9)


def test_signal_weight_scales_the_default_weight() -> None:
    cal = Calibration.default()
    scores = {"heuristic_baseline": 1.0, "lm_features_gpt2": 0.0}
    # heuristic 0.25 of 1.25; with an abstaining weight of 0.5 → 0.125 of 1.125
    assert cal.fuse(scores, {"heuristic_baseline": 1.0}) == pytest.approx(0.2)
    assert cal.fuse(scores, {"heuristic_baseline": 0.5}) == pytest.approx(0.125 / 1.125)


def test_calibration_is_not_claimed_when_a_fusion_detector_is_missing() -> None:
    from app.application.document_service import DocumentAnalysisService
    from app.infrastructure.ingestion import DocumentExtractor
    from tests.doc_factory import make_docx
    from tests.fakes import FakeCheap, FakeExpensive

    class Provider:
        def cheap_detectors(self):
            return [FakeCheap()]

        def expensive_ready(self):
            return [FakeExpensive("lm_features_gpt2")]  # no modernbert

        def calibration(self):
            return parse_calibration(ARTIFACT)

        def count_tokens(self, text):
            return 1

        def tier(self):
            return "standard"

    svc = DocumentAnalysisService(DocumentExtractor(), Provider())
    doc, ws = svc.prepare(make_docx(), "t.docx")
    *_, last = svc.run(doc, ws)
    assert last.report.calibration_version == "uncalibrated"
    assert any("modernbert" in n for n in last.report.notes)
