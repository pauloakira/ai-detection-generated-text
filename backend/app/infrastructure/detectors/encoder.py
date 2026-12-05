"""EncoderDetector — fine-tuned ModernBERT classifier
(`GeorgeDrayson/modernbert-ai-detection`). Ensemble member, never solo.

Raw output: softmax(logits)[AI class]; exposed to calibration as features `prob`
and `logit` (= log(prob / (1 − prob))).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from app.domain.calibration import Calibration
from app.domain.models import ModelInfo, Signal
from app.infrastructure.detectors.torch_runtime import INFERENCE_LOCK, LoadState, pick_device
from app.infrastructure.models_repo import ModelRepository

NAME = "modernbert"
VERSION = "1.0.0"
AI_CLASS = 1  # label 1 = machine-generated for this checkpoint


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

    def load(self) -> None:
        if not self.state.begin():
            return
        path = self._repo.hf_snapshot(self.repo_id)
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
            self.state.finish("ready", f"{device} {str(dtype).removeprefix('torch.')}")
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
        return ModelInfo(
            name=NAME,
            version=VERSION,
            description="Fine-tuned ModernBERT-base AI-text classifier (published checkpoint).",
            loaded=self.ready(),
            status=self.state.status,
            cost="expensive",
            detail=self.state.detail,
        )
