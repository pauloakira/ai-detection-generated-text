"""Which ModernBERT weights the encoder loads, as named by the calibration.

No real model is loaded: transformers' loaders are replaced by fakes that record
the folder they were given.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.domain.calibration import Calibration
from app.infrastructure.calibration_loader import parse_calibration
from app.infrastructure.detectors.encoder import EncoderDetector
from app.infrastructure.models_repo import ModelRepository

FT = "models/modernbert-ft-20261205"
WEIGHTS = b"fine-tuned weights"
SHA = hashlib.sha256(WEIGHTS).hexdigest()
STOCK = "GeorgeDrayson/modernbert-ai-detection"


def calibration(**modernbert: Any) -> Calibration:
    return parse_calibration({
        "version": "2026.12.1",
        "detectors": {"modernbert": {"features": ["logit"],
                                     "scaler": {"mean": [0.0], "std": [1.0]},
                                     "coef": [1.0], "intercept": 0.0, **modernbert}},
        "operating_points": [{"target_fpr": 0.01, "threshold": 0.8,
                              "sensitivity": 0.7, "specificity": 0.99}],
    })


def make_models_dir(tmp_path: Path, weights: bytes | None = WEIGHTS) -> Path:
    root = tmp_path / "models_dir"
    stock = root / "hf_cache/hub/models--GeorgeDrayson--modernbert-ai-detection"
    (stock / "snapshots/abc").mkdir(parents=True)
    (stock / "refs").mkdir()
    (stock / "refs/main").write_text("abc")
    if weights is not None:
        (root / FT).mkdir(parents=True)
        (root / FT / "model.safetensors").write_bytes(weights)
    return root


def encoder(root: Path, cal: Calibration) -> EncoderDetector:
    return EncoderDetector(ModelRepository(artifacts_dir=root, models_dir=root),
                           lambda: cal, device="cpu")


@pytest.fixture
def loaded_from(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace transformers' loaders; returns the folders they were asked to load."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    seen: list[str] = []

    class Tok:
        def __call__(self, *a: Any, **k: Any) -> Any:
            return SimpleNamespace(to=lambda d: {})

    class Model:
        config = SimpleNamespace(num_labels=2)

        def to(self, d: Any) -> Model:
            return self

        def eval(self) -> Model:
            return self

        def __call__(self, **k: Any) -> Any:
            return SimpleNamespace(logits=torch.zeros(1, 2))

    def tok_loader(path: str, **k: Any) -> Tok:
        seen.append(path)
        return Tok()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tok_loader)
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained",
                        lambda path, **k: Model())
    return seen


def test_no_model_fields_loads_the_stock_checkpoint(tmp_path: Path,
                                                    loaded_from: list[str]) -> None:
    root = make_models_dir(tmp_path)
    for cal in (Calibration.default(),  # no calibration at all
                calibration(model=STOCK, revision="r1")):  # 2026.12.0: a Hub id, no hash
        enc = encoder(root, cal)
        enc.load()
        assert enc.ready(), enc.state.detail
        assert loaded_from[-1].endswith("snapshots/abc")
        assert "published checkpoint" in enc.info().description


def test_valid_local_weights_are_verified_and_loaded(tmp_path: Path,
                                                     loaded_from: list[str]) -> None:
    root = make_models_dir(tmp_path)
    enc = encoder(root, calibration(model=FT, model_sha256=SHA.upper()))
    enc.load()
    assert enc.ready(), enc.state.detail
    assert loaded_from == [str((root / FT).resolve())]
    assert FT in enc.state.detail
    assert "sha256 verified" in enc.info().description


def test_missing_folder_is_unavailable_not_stock(tmp_path: Path,
                                                 loaded_from: list[str]) -> None:
    root = make_models_dir(tmp_path, weights=None)
    enc = encoder(root, calibration(model=FT, model_sha256=SHA))
    enc.load()
    assert enc.state.status == "unavailable"
    assert "not found under MODELS_DIR" in enc.state.detail
    assert loaded_from == []  # never fell back to the stock checkpoint
    assert not enc.info().loaded and "published" not in enc.info().description


def test_hash_mismatch_is_unavailable(tmp_path: Path, loaded_from: list[str]) -> None:
    root = make_models_dir(tmp_path, weights=b"other weights")
    enc = encoder(root, calibration(model=FT, model_sha256=SHA))
    enc.load()
    assert enc.state.status == "unavailable"
    assert "does not match" in enc.state.detail and SHA[:12] in enc.state.detail
    assert loaded_from == []


@pytest.mark.parametrize("bad", ["", "abc", "z" * 64])
def test_malformed_hash_or_missing_path_is_unavailable(tmp_path: Path,
                                                       loaded_from: list[str],
                                                       bad: str) -> None:
    root = make_models_dir(tmp_path)
    cal = (calibration(model_sha256=SHA) if bad == "" else
           calibration(model=FT, model_sha256=bad))
    enc = encoder(root, cal)
    enc.load()
    assert enc.state.status == "unavailable" and loaded_from == []


@pytest.mark.parametrize("model", ["/etc", "../outside", "models/../../outside",
                                   "~/weights", "link"])
def test_paths_outside_models_dir_are_rejected(tmp_path: Path, loaded_from: list[str],
                                               model: str) -> None:
    root = make_models_dir(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "model.safetensors").write_bytes(WEIGHTS)  # valid hash, wrong place
    os.symlink(outside, root / "link")
    enc = encoder(root, calibration(model=model, model_sha256=SHA))
    enc.load()
    assert enc.state.status == "unavailable"
    assert "rejected" in enc.state.detail
    assert loaded_from == []


def test_loader_keeps_model_fields(tmp_path: Path) -> None:
    entry = calibration(model=FT, model_sha256=f" {SHA.upper()} ").detectors["modernbert"]
    assert (entry.model, entry.model_sha256) == (FT, SHA)
    entry = calibration().detectors["modernbert"]
    assert (entry.model, entry.model_sha256) == (None, None)
