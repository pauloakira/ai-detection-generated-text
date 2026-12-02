"""Detector adapters: maths of the GPT-2 feature extractor (tiny random model, no
weights needed), registry tiers, and an opt-in check against the real models."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from app.domain.calibration import Calibration
from app.infrastructure.models_repo import ModelRepository
from app.infrastructure.settings import Settings

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


class CharTokenizer:
    """Minimal HF-like tokenizer: one token per byte, right padding."""

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False,
                 max_length=None, add_special_tokens=True):
        single = isinstance(texts, str)
        seqs = [[b % 97 for b in t.encode()][: max_length or None] for t in
                ([texts] if single else texts)]
        if return_tensors is None:
            return {"input_ids": seqs[0] if single else seqs}
        width = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), width, dtype=torch.long)
        mask = torch.zeros(len(seqs), width, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _tiny_lm_detector(vocab_chunk: int):
    from app.infrastructure.detectors.lm_features import LMFeaturesDetector

    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=97, n_positions=128, n_embd=16, n_layer=1,
                                  n_head=2)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    det = LMFeaturesDetector(ModelRepository(models_dir=Path("/nonexistent"),
                                             artifacts_dir=Path(".")),
                             Calibration.default, vocab_chunk=vocab_chunk)
    det._model, det._tok, det.device = model, CharTokenizer(), "cpu"
    det.state.finish("ready")
    return det, model


def _reference(model, text: str) -> dict[str, float]:
    """Unbatched, unchunked maths straight from research/spikes/runtime/common.py."""
    ids = torch.tensor([[b % 97 for b in text.encode()]])
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1].float()
    labels = ids[0, 1:]
    lp = torch.log_softmax(logits, -1)
    ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    rank = (lp > ll.unsqueeze(-1)).sum(-1).float() + 1.0
    p = lp.exp()
    mu = (p * lp).sum(-1)
    var = (p * lp.square()).sum(-1) - mu.square()
    return {
        "log_likelihood": ll.mean().item(),
        "log_rank": rank.log().mean().item(),
        "entropy": (-mu).mean().item(),
        "fastdetect_crit": ((ll.sum() - mu.sum()) / var.sum().sqrt()).item(),
    }


def test_lm_features_match_reference_with_batching_padding_and_chunking() -> None:
    texts = ["The cat sat on the mat and looked around.", "Short one.",
             "A considerably longer sentence, padded against the others in the batch."]
    det, model = _tiny_lm_detector(vocab_chunk=7)  # tiny chunks: many lm_head slices
    got = det.features(texts)
    for text, feats in zip(texts, got, strict=True):
        ref = _reference(model, text)
        for k, v in ref.items():
            assert feats[k] == pytest.approx(v, rel=1e-4, abs=1e-4), k
        assert feats["n_tokens"] == len(text.encode())


def test_lm_signals_carry_features_and_calibrated_score() -> None:
    det, _ = _tiny_lm_detector(vocab_chunk=1024)
    (sig,) = det.analyze_batch(["Some text to score here."])
    feats = dict(sig.features)
    assert set(feats) >= {"log_likelihood", "log_rank", "entropy", "fastdetect_crit"}
    # Default calibration: σ(1.6·(crit − 2.3))
    expected = 1 / (1 + math.exp(-1.6 * (feats["fastdetect_crit"] - 2.3)))
    assert sig.score == pytest.approx(expected, abs=1e-3)
    empty = det.features(["", "x"])
    assert empty[0]["n_tokens"] == 0 and empty[1]["n_tokens"] == 0


def test_registry_lite_when_models_dir_missing(tmp_path: Path) -> None:
    from app.infrastructure.detectors.registry import DetectorRegistry

    s = Settings(models_dir=tmp_path / "unplugged", artifacts_dir=tmp_path, load_models=True)
    reg = DetectorRegistry(s)
    reg.start_background_load()
    assert reg.tier() == "lite" and not reg.loading()
    statuses = {m.name: m.status for m in reg.models()}
    assert statuses["lm_features_gpt2"] == "unavailable"
    assert statuses["modernbert"] == "unavailable"
    assert [d.info().name for d in reg.cheap_detectors()] == ["heuristic_baseline"]
    assert reg.count_tokens("one two three") >= 3


def test_registry_reports_missing_model_files(tmp_path: Path) -> None:
    from app.infrastructure.detectors.registry import DetectorRegistry

    reg = DetectorRegistry(Settings(models_dir=tmp_path, artifacts_dir=tmp_path))
    reg.load_all()  # synchronous for the test
    assert reg.tier() == "lite"
    assert "not found" in reg.lm.info().detail


REAL = os.environ.get("RUN_MODEL_TESTS") == "1"


@pytest.mark.skipif(not REAL, reason="set RUN_MODEL_TESTS=1 and MODELS_DIR to run")
def test_real_models_load_and_rank_texts() -> None:
    from app.infrastructure.detectors.registry import DetectorRegistry

    s = Settings(models_dir=Path(os.environ["MODELS_DIR"]), artifacts_dir=Path("."))
    reg = DetectorRegistry(s)
    reg.load_all()
    assert reg.tier() == "standard"
    human = ("I'd been meaning to fix the gutter for weeks, but every Saturday something came "
             "up - my sister's car, the dog's ear infection, the thing with the fence.")
    ai = ("Artificial intelligence has emerged as a transformative force across numerous "
          "industries, reshaping the way organizations operate and deliver value.")
    h, a = reg.lm.analyze_batch([human, ai])
    assert dict(h.features)["fastdetect_crit"] < dict(a.features)["fastdetect_crit"]
    assert reg.lm.analyze(ai).score == pytest.approx(a.score, abs=0.02)  # batch ≈ single
