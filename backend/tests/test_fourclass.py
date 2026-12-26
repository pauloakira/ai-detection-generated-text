"""Four-class encoder heads, normaliser version 2 and the staging overrides."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import sys
import warnings
from pathlib import Path

import pytest

from app.domain.calibration import Calibration
from app.infrastructure.calibration_loader import load_calibration, parse_calibration
from app.infrastructure.detectors.encoder import EncoderDetector, WeightsError
from app.infrastructure.models_repo import ModelRepository
from app.infrastructure.preprocessing.normalizer import normalize, normalize_with_map

REPO_ROOT = Path(__file__).resolve().parents[2]
TEXTNORM = REPO_ROOT / "research/data/pipeline/textnorm.py"


def calibration(window: dict | None = None, **modernbert) -> Calibration:
    return parse_calibration({
        "version": "staging-test",
        "window": window or {},
        "detectors": {"modernbert": {"features": ["logit"],
                                     "scaler": {"mean": [0.0], "std": [1.0]},
                                     "coef": [1.0], "intercept": 0.0, **modernbert}},
        "operating_points": [{"target_fpr": 0.01, "threshold": 0.8,
                              "sensitivity": 0.7, "specificity": 0.99}],
    })


def encoder(cal: Calibration, tmp_path: Path, **kw) -> EncoderDetector:
    return EncoderDetector(ModelRepository(artifacts_dir=tmp_path, models_dir=tmp_path),
                           lambda: cal, device="cpu", **kw)


# --- calibration contract (docs/research-data_calibration.md §16.6) ------------------

def test_contract_fields_parse_and_default_to_the_binary_v1_model() -> None:
    cal = calibration({"normaliser_version": 2}, num_labels=4, ai_classes=[2, 3],
                      class_names=["human", "edited_human", "ai", "edited_ai"])
    mb = cal.detectors["modernbert"]
    assert (cal.window.normaliser_version, mb.num_labels, mb.ai_classes) == (2, 4, (2, 3))
    plain = calibration()
    assert plain.window.normaliser_version == 1
    assert (plain.detectors["modernbert"].num_labels, plain.detectors["modernbert"].ai_classes) \
        == (None, None)


@pytest.mark.parametrize("bad", [
    {"window": {"normaliser_version": 3}},
    {"num_labels": 4, "ai_classes": [4]},
    {"num_labels": 4, "ai_classes": [0, 1, 2, 3]},
    {"ai_classes": [1]},  # no num_labels to check them against
])
def test_bad_contract_fields_reject_the_file(bad: dict) -> None:
    window = bad.pop("window", None)
    with pytest.raises(ValueError):
        calibration(window, **bad)


# --- head scoring --------------------------------------------------------------------

def _ai_logit(lg):  # research/data/pipeline/finetune.py
    k = lg.shape[1]
    return lg[:, k // 2:].logsumexp(1) - lg[:, :k // 2].logsumexp(1)


def test_four_class_head_scores_p_of_the_upper_half(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    enc = encoder(Calibration.default(), tmp_path)
    enc.num_labels, enc.ai_classes = 4, enc.head_classes(4)
    assert enc.ai_classes == (2, 3)
    lg = torch.tensor([[2.0, 1.0, -1.0, 0.5], [-3.0, 0.0, 4.0, 1.0]])
    feats = enc.head_features(lg)
    want = _ai_logit(lg).tolist()
    for f, z in zip(feats, want, strict=True):
        assert f["logit"] == pytest.approx(z)
        p_ai = float(torch.softmax(lg, -1)[feats.index(f), 2:].sum())
        assert f["prob"] == pytest.approx(p_ai)


def test_binary_head_is_scored_as_before(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    enc = encoder(Calibration.default(), tmp_path)
    assert enc.head_classes(2) == (1,)
    lg = torch.tensor([[0.3, 2.0], [5.0, -9.0]])
    for f, row in zip(enc.head_features(lg), lg, strict=True):
        p = float(torch.softmax(row, -1)[1])
        q = min(max(p, 1e-6), 1 - 1e-6)
        assert (f["prob"], f["logit"]) == (p, math.log(q / (1 - q)))


def test_ai_classes_from_the_calibration_win(tmp_path: Path) -> None:
    enc = encoder(calibration(num_labels=4, ai_classes=[2]), tmp_path)
    assert enc.head_classes(4) == (2,)


def test_head_must_match_the_calibration(tmp_path: Path) -> None:
    with pytest.raises(WeightsError, match="calibration expects 4"):
        encoder(calibration(num_labels=4, ai_classes=[2, 3]), tmp_path).head_classes(2)
    with pytest.raises(WeightsError, match="binary head"):
        encoder(calibration(), tmp_path).head_classes(4)  # e.g. 2026.12.4 + a candidate
    # Uncalibrated runs may load a k-class head (staging smoke tests); never "calibrated".
    assert encoder(Calibration.default(), tmp_path).head_classes(4) == (2, 3)


# --- normaliser version 2 ------------------------------------------------------------

def _textnorm():
    spec = importlib.util.spec_from_file_location("_research_textnorm", TEXTNORM)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # '\w' in its docstring
        spec.loader.exec_module(mod)
    return mod


GLUED = [
    "In this chapter we present results.The mesh was refined.",
    "It works!Then it fails?Maybe not.",
    "See Fig.A for details.",  # 'g.A' — needs two lowercase letters before the stop
    "Version 2.0 is out. e.g.The rule needs [a-z]{2}: ok.Ok",
    "U.S.Army and etc.Done and no.no",
    "Ｆｕｌｌｗｉｄｔｈ ｔｅｘｔ.Ａｎｄ more\u200b.Glued",
    "line one ends.\nNext line starts.Here",
]


@pytest.mark.skipif(not TEXTNORM.is_file(), reason="research/data not in this checkout")
def test_backend_normaliser_agrees_with_textnorm_for_both_versions() -> None:
    tn = _textnorm()
    rng = random.Random(7)
    alphabet = "abcXYZ.!? \n\u200bаеοΑ" + "ﬁ"
    fuzz = ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
            for _ in range(2000)]
    for s in GLUED + fuzz:
        ref1 = tn.normalise(s)
        ref2 = tn.repair_glue(tn.normalise(s))
        # Backend keeps line breaks for display; windows re-join words with spaces.
        assert " ".join(normalize(s, 1).split()) == ref1, s
        assert " ".join(normalize(s, 2).split()) == ref2, s
    assert tn.repair_glue("results.The") == "results. The"


def test_glue_repair_keeps_the_offset_map() -> None:
    src = "We present results.The mesh"
    out, mp = normalize_with_map(src, 2)
    assert out == "We present results. The mesh"
    assert len(mp) == len(out) + 1 and mp[-1] == len(src)
    assert src[mp[out.index("The")]] == "T"
    assert mp[out.index(" The")] == src.index("The")  # inserted space maps to the next char
    assert normalize_with_map(src, 1)[0] == src


def test_document_service_normalises_with_the_calibration_version() -> None:
    from app.application.document_service import DocumentAnalysisService
    from app.infrastructure.ingestion import DocumentExtractor

    text = ("We present results.The mesh was refined. " * 40).encode()

    class Provider:
        def __init__(self, cal):
            self.cal = cal

        def calibration(self):
            return self.cal

    for version, glued in ((1, True), (2, False)):
        svc = DocumentAnalysisService(DocumentExtractor(),
                                      Provider(calibration({"normaliser_version": version})))
        doc, windows = svc.prepare(text, "t.txt")
        assert ("results.The" in doc.text) is glued
        assert ("results.The" in windows[0].text) is glued


# --- staging overrides ---------------------------------------------------------------

def test_calibration_file_overrides_the_folder_scan(tmp_path: Path) -> None:
    live = tmp_path / "calibration/2026.12.4"
    live.mkdir(parents=True)
    body = {"version": "2026.12.4", "created": "2026-12-20",
            "operating_points": [{"target_fpr": 0.01, "threshold": 0.8,
                                  "sensitivity": 0.7, "specificity": 0.99}]}
    (live / "calibration.json").write_text(json.dumps(body))
    staging = tmp_path / "datasets/staging_calibration/2026.12.9"
    staging.mkdir(parents=True)
    (staging / "calibration.json").write_text(
        json.dumps({**body, "version": "2026.12.9", "created": "2026-01-01",
                    "window": {"normaliser_version": 2}}))
    repo = ModelRepository(artifacts_dir=tmp_path, models_dir=tmp_path)
    assert load_calibration(repo).version == "2026.12.4"  # default unchanged
    cal = load_calibration(repo, file=staging / "calibration.json")
    assert cal.version == "2026.12.9" and cal.window.normaliser_version == 2
    missing = load_calibration(repo, file=tmp_path / "nope.json")
    assert not missing.calibrated and missing.error  # a missing staging file is reported


def test_settings_read_the_staging_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.infrastructure.settings import Settings

    monkeypatch.setenv("CALIBRATION_FILE", "/x/calibration.json")
    monkeypatch.setenv("ENCODER_MODEL_DIR", "/x/models/H15")
    s = Settings.from_env()
    assert s.calibration_file == Path("/x/calibration.json")
    assert s.encoder_model_dir == Path("/x/models/H15")
    monkeypatch.delenv("CALIBRATION_FILE")
    monkeypatch.delenv("ENCODER_MODEL_DIR")
    s = Settings.from_env()
    assert s.calibration_file is None and s.encoder_model_dir is None


def test_encoder_model_dir_override_still_checks_the_calibration_hash(tmp_path: Path) -> None:
    folder = tmp_path / "staging/H15"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"candidate")
    enc = encoder(calibration(model="models/other", model_sha256="0" * 64), tmp_path,
                  model_dir_override=folder)
    with pytest.raises(WeightsError, match="does not match"):
        enc.resolve_weights()
    enc = encoder(Calibration.default(), tmp_path, model_dir_override=folder)
    assert enc.resolve_weights() == (folder, str(folder))
    enc = encoder(Calibration.default(), tmp_path, model_dir_override=tmp_path / "missing")
    enc.load()
    assert enc.state.status == "unavailable" and "no config.json" in enc.state.detail


# --- the live binary model is untouched ----------------------------------------------

REAL = os.environ.get("RUN_MODEL_TESTS") == "1"
LIVE_TEXTS = [
    "The proposed framework demonstrates consistent improvements across all evaluated "
    "benchmarks, highlighting its robustness and scalability.",
    "We measured the beam deflection twice because the first gauge reading looked off; "
    "the second run agreed with the hand calculation.",
    "In this chapter, we present the numerical results.The mesh was refined near the "
    "boundary.",
]
# Scores from main's encoder (33e1a62) on CPU fp32, modernbert-ft-20261205 + 2026.12.4.
LIVE_SCORES = [(0.9955, 0.99955, 7.71363), (0.2591, 0.15137, -1.7239),
               (0.0824, 0.02376, -3.71571)]


@pytest.mark.skipif(not REAL, reason="set RUN_MODEL_TESTS=1 and MODELS_DIR to run")
def test_live_binary_model_scores_are_unchanged() -> None:
    repo = ModelRepository(models_dir=Path(os.environ["MODELS_DIR"]))
    cal = load_calibration(repo, "2026.12.4")
    assert cal.calibrated, cal.error
    enc = EncoderDetector(repo, lambda: cal, device="cpu")
    enc.load()
    assert enc.ready(), enc.state.detail
    assert (enc.num_labels, enc.ai_classes) == (2, (1,))
    for sig, (score, prob, logit) in zip(enc.analyze_batch(LIVE_TEXTS), LIVE_SCORES,
                                         strict=True):
        f = dict(sig.features)
        assert (sig.score, f["prob"], f["logit"]) == (score, prob, logit)
