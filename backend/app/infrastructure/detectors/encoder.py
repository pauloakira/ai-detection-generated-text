"""EncoderDetector — fine-tuned ModernBERT classifier. Ensemble member, never solo.

Weights: the published checkpoint (`GeorgeDrayson/modernbert-ai-detection`) from the
Hugging Face cache, unless the calibration names local weights
(`detectors.modernbert.model` + `model_sha256`): then that folder under MODELS_DIR is
loaded after its `model.safetensors` matches the hash. If it is missing or differs the
detector is unavailable (never the stock model under a calibration fitted for other
weights), so the fused result reads "uncalibrated" and `/models` says why.

Heads: a binary head scores softmax(logits)[1], as always. A k-class head (the
four-class candidates: 0 human, 1 edited human, 2 AI, 3 edited AI) scores the logit of
P(accusing classes) = logsumexp(z[ai]) − logsumexp(z[rest]), with the accusing classes
from the calibration's `ai_classes` or, if absent, the upper half (as `ai_logit` in
research/data/pipeline/finetune.py). A calibration fitted on a binary model never runs
a k-class one, and `num_labels` must match the loaded config.

Staging: `ENCODER_MODEL_DIR` points at a model folder outside the calibration's path
(e.g. a candidate under datasets/staging_models); a calibration hash still applies.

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
        model_dir_override: Path | None = None,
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
        self.model_dir_override = model_dir_override
        self.num_labels = 2
        self.ai_classes: tuple[int, ...] = (AI_CLASS,)

    def resolve_weights(self) -> tuple[Path | None, str]:
        """(folder to load, label). Folder None = stock checkpoint not cached.
        Raises WeightsError when the calibration names local weights that cannot be used."""
        entry = self._calibration().detectors.get(NAME)
        if self.model_dir_override is not None:
            folder = self.model_dir_override.expanduser()
            self.source = str(folder)
            if not (folder / "config.json").is_file():
                raise WeightsError(f"ENCODER_MODEL_DIR {folder} has no config.json")
            if entry is not None and entry.model_sha256:
                self._verify(folder, entry.model_sha256, str(folder), "")
            return folder, str(folder)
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
        self._verify(folder, want, entry.model, " under MODELS_DIR")
        return folder, entry.model

    @staticmethod
    def _verify(folder: Path, want: str, label: str, where: str) -> None:
        if not _SHA256.fullmatch(want):
            raise WeightsError(f"model_sha256 {want!r} is not a sha256 hex digest")
        weights = folder / WEIGHTS_FILE
        if not weights.is_file():
            raise WeightsError(f"{label}/{WEIGHTS_FILE} not found{where}")
        got = sha256_file(weights)
        if got != want:
            raise WeightsError(f"{label}/{WEIGHTS_FILE} sha256 {got[:12]}… does not "
                               f"match the calibration's {want[:12]}…")

    def head_classes(self, num_labels: int) -> tuple[int, ...]:
        """Accusing classes for a head with `num_labels` outputs, or WeightsError when the
        calibration was fitted on a different head."""
        cal = self._calibration()
        entry = cal.detectors.get(NAME)
        want_k = entry.num_labels if entry is not None else None
        if want_k is not None and want_k != num_labels:
            raise WeightsError(f"model has {num_labels} labels, calibration expects {want_k}")
        if want_k is None and num_labels != 2 and cal.calibrated:
            raise WeightsError(f"model has {num_labels} labels but calibration "
                               f"{cal.version} was fitted on a binary head")
        if entry is not None and entry.ai_classes is not None:
            return entry.ai_classes
        if num_labels == 2:
            return (AI_CLASS,)
        if num_labels < 2:
            raise WeightsError(f"model has {num_labels} label(s); need at least 2")
        return tuple(range(num_labels // 2, num_labels))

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
            k = int(model.config.num_labels)
            ai_classes = self.head_classes(k)
            model.to(device).eval()
            with torch.inference_mode():
                model(**tok("Warm up.", return_tensors="pt").to(device))
            self._tok, self._model, self.device = tok, model, device
            self.num_labels, self.ai_classes = k, ai_classes
            head = "" if k == 2 else f", {k}-class head, AI = {list(ai_classes)}"
            self.state.finish("ready", f"{self.source}, {device} "
                                       f"{str(dtype).removeprefix('torch.')}{head}")
        except WeightsError as e:
            self.state.finish("unavailable", str(e))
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
            feats_list = self.head_features(logits)
        cal = self._calibration()
        out = []
        for feats in feats_list:
            p = feats["prob"]
            out.append(Signal(
                detector=NAME, version=VERSION,
                score=round(cal.detector_probability(NAME, p, feats), 4),
                features=tuple((k, round(v, 5)) for k, v in feats.items()),
            ))
        return out

    def head_features(self, logits: Any) -> list[dict[str, float]]:
        """`prob` and `logit` of the accusing classes, per row of a (n, k) logits tensor."""
        import torch

        if self.num_labels == 2 and self.ai_classes == (AI_CLASS,):
            # Binary head: exactly the scores the live calibrations were fitted on.
            probs = torch.softmax(logits, dim=-1)[:, AI_CLASS].cpu().tolist()
            out = []
            for p in probs:
                q = min(max(p, 1e-6), 1 - 1e-6)
                out.append({"prob": p, "logit": math.log(q / (1 - q))})
            return out
        ai = list(self.ai_classes)
        rest = [c for c in range(logits.shape[1]) if c not in self.ai_classes]
        z = (logits[:, ai].logsumexp(1) - logits[:, rest].logsumexp(1)).cpu().tolist()
        return [{"prob": 1.0 / (1.0 + math.exp(-v)) if v > -700 else 0.0, "logit": v}
                for v in z]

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
