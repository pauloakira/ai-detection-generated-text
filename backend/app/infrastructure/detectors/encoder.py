"""EncoderDetector — fine-tuned ModernBERT classifier. Ensemble member, never solo.

Weights: the published checkpoint (`GeorgeDrayson/modernbert-ai-detection`) from the
Hugging Face cache, unless the calibration names local weights
(`detectors.modernbert.model` + `model_sha256`): then that folder under MODELS_DIR is
loaded after its `model.safetensors` matches the hash. If it is missing or differs the
detector is unavailable (never the stock model under a calibration fitted for other
weights), so the fused result reads "uncalibrated" and `/models` says why.

Raw output: softmax(logits)[AI class]; exposed to calibration as features `prob`
and `logit` (= log(prob / (1 − prob))).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from app.domain.calibration import Calibration
from app.domain.models import ModelInfo, Signal
from app.infrastructure.detectors.torch_runtime import INFERENCE_LOCK, LoadState, pick_device
from app.infrastructure.models_repo import ModelRepository

NAME = "modernbert"
VERSION = "1.0.0"
AI_CLASS = 1  # label 1 = machine-generated for this checkpoint
WEIGHTS_FILE = "model.safetensors"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


class WeightsError(Exception):
    """The weights the calibration asks for cannot be used (reason in the message)."""


class EncoderDetector:
    def __init__(
        self,
        repo: ModelRepository,
        calibration: Callable[[], Calibration],
        device: str = "auto",
        repo_id: str = "GeorgeDrayson/modernbert-ai-detection",
        max_tokens: int = 512,
    ) -> None:
        self._repo = repo
        self._calibration = calibration
        self._device_pref = device
        self.repo_id = repo_id
        self.max_tokens = max_tokens
        self.state = LoadState()
        self.device = "cpu"
        self._model: Any = None
        self._tok: Any = None
        self.source = repo_id  # what was (or will be) loaded, for /models

    def resolve_weights(self) -> tuple[Path | None, str]:
        """(folder to load, label). Folder None = stock checkpoint not cached.
        Raises WeightsError when the calibration names local weights that cannot be used."""
        entry = self._calibration().detectors.get(NAME)
        if entry is None or not entry.model_sha256:
            return self._repo.hf_snapshot(self.repo_id), self.repo_id
        want = entry.model_sha256
        self.source = entry.model or "(no model path)"
        if not _SHA256.fullmatch(want):
            raise WeightsError(f"model_sha256 {want!r} is not a sha256 hex digest")
        if not entry.model:
            raise WeightsError("calibration gives model_sha256 but no model path")
        try:
            folder = self._repo.local_path(entry.model)
        except ValueError as e:
            raise WeightsError(f"calibration model path rejected: {e}") from e
        weights = folder / WEIGHTS_FILE
        if not weights.is_file():
            raise WeightsError(f"{entry.model}/{WEIGHTS_FILE} not found under MODELS_DIR")
        got = sha256_file(weights)
        if got != want:
            raise WeightsError(f"{entry.model}/{WEIGHTS_FILE} sha256 {got[:12]}… does not "
                               f"match the calibration's {want[:12]}…")
        return folder, entry.model

    def load(self) -> None:
        if not self.state.begin():
            return
        try:
            path, self.source = self.resolve_weights()
        except WeightsError as e:
            self.state.finish("unavailable", str(e))
            return
        except OSError as e:
            self.state.finish("unavailable", f"cannot read weights: {e}")
            return
        if path is None:
            self.state.finish("unavailable", f"{self.repo_id} not found under MODELS_DIR")
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            self.state.finish("unavailable", "torch/transformers not installed")
            return
        try:
            self._repo.configure_hf_env()
            device, dtype = pick_device(self._device_pref)
            tok = AutoTokenizer.from_pretrained(str(path))
            model = AutoModelForSequenceClassification.from_pretrained(str(path), dtype=dtype)
            model.to(device).eval()
            with torch.inference_mode():
                model(**tok("Warm up.", return_tensors="pt").to(device))
            self._tok, self._model, self.device = tok, model, device
            self.state.finish("ready", f"{self.source}, {device} "
                                       f"{str(dtype).removeprefix('torch.')}")
        except Exception as e:  # noqa: BLE001
            self.state.finish("failed", f"{type(e).__name__}: {e}")

    def ready(self) -> bool:
        return self.state.status == "ready"

    def analyze(self, text: str) -> Signal:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: Sequence[str]) -> list[Signal]:
        if not self.ready():
            raise RuntimeError(f"{NAME} is not loaded ({self.state.status})")
        import torch

        enc = self._tok(list(texts), return_tensors="pt", padding=True, truncation=True,
                        max_length=self.max_tokens).to(self.device)
        with INFERENCE_LOCK, torch.inference_mode():
            logits = self._model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1)[:, AI_CLASS].cpu().tolist()
        cal = self._calibration()
        out = []
        for p in probs:
            q = min(max(p, 1e-6), 1 - 1e-6)
            feats = {"prob": p, "logit": math.log(q / (1 - q))}
            out.append(Signal(
                detector=NAME, version=VERSION,
                score=round(cal.detector_probability(NAME, p, feats), 4),
                features=tuple((k, round(v, 5)) for k, v in feats.items()),
            ))
        return out

    def info(self) -> ModelInfo:
        if self.source == self.repo_id:
            weights = "published checkpoint"
        else:
            verified = ", sha256 verified" if self.ready() else ""
            weights = f"local fine-tune {self.source}{verified}"
        return ModelInfo(
            name=NAME,
            version=VERSION,
            description=f"ModernBERT-base AI-text classifier ({weights}).",
            loaded=self.ready(),
            status=self.state.status,
            cost="expensive",
            detail=self.state.detail,
        )
