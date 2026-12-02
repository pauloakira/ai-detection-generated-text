"""LMFeaturesDetector — GPT-2, one forward pass per batch of windows.

Per window it computes (same maths as research/spikes/runtime/common.py):
  * log_likelihood  — mean log p(xₜ | x<t)
  * log_rank        — mean log rank of the observed token (rank 1 = top choice)
  * entropy         — mean predictive entropy (nats)
  * fastdetect_crit — analytic Fast-DetectGPT criterion (Bao et al. 2024) with the
                      same model as sampler and scorer: (Σ ll − Σ μ) / √(Σ σ²)
and maps them to P(AI) through the calibration (logistic over standardised
features; a documented hand-set default when uncalibrated).

Memory: only the final hidden states are kept for the whole batch; the
vocabulary-sized logits (50 257 per token) are computed for at most
`vocab_chunk` token positions at a time and reduced immediately, so peak RAM is
bounded regardless of batch size.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from app.domain.calibration import Calibration
from app.domain.models import ModelInfo, Signal
from app.infrastructure.detectors.torch_runtime import INFERENCE_LOCK, LoadState, pick_device
from app.infrastructure.models_repo import ModelRepository

NAME = "lm_features_gpt2"
VERSION = "1.0.0"
FEATURES = ("log_likelihood", "log_rank", "entropy", "fastdetect_crit")


class LMFeaturesDetector:
    def __init__(
        self,
        repo: ModelRepository,
        calibration: Callable[[], Calibration],
        device: str = "auto",
        repo_id: str = "openai-community/gpt2",
        max_tokens: int = 512,
        vocab_chunk: int = 1024,
    ) -> None:
        self._repo = repo
        self._calibration = calibration
        self._device_pref = device
        self.repo_id = repo_id
        self.max_tokens = max_tokens
        self.vocab_chunk = vocab_chunk
        self.state = LoadState()
        self.device = "cpu"
        self._model: Any = None
        self._tok: Any = None

    # --- lifecycle ----------------------------------------------------------
    def load(self) -> None:
        if not self.state.begin():
            return
        path = self._repo.hf_snapshot(self.repo_id)
        if path is None:
            self.state.finish("unavailable", f"{self.repo_id} not found under MODELS_DIR")
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            self.state.finish("unavailable", "torch/transformers not installed")
            return
        try:
            self._repo.configure_hf_env()
            device, dtype = pick_device(self._device_pref)
            tok = AutoTokenizer.from_pretrained(str(path))
            tok.pad_token = tok.eos_token
            tok.padding_side = "right"
            model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype)
            model.to(device).eval()
            with torch.inference_mode():  # warm-up compiles MPS kernels once
                ids = tok("Warm up.", return_tensors="pt").to(device)
                model(**ids)
            self._tok, self._model, self.device = tok, model, device
            self.state.finish("ready", f"{device} {str(dtype).removeprefix('torch.')}")
        except Exception as e:  # noqa: BLE001 — report, keep the app on Lite
            self.state.finish("failed", f"{type(e).__name__}: {e}")

    def ready(self) -> bool:
        return self.state.status == "ready"

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text, add_special_tokens=False)["input_ids"])

    # --- Detector port --------------------------------------------------------
    def analyze(self, text: str) -> Signal:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: Sequence[str]) -> list[Signal]:
        if not self.ready():
            raise RuntimeError(f"{NAME} is not loaded ({self.state.status})")
        cal = self._calibration()
        out: list[Signal] = []
        for feats in self.features(texts):
            raw = _default_raw_score(feats)
            score = cal.detector_probability(NAME, raw, feats)
            out.append(Signal(
                detector=NAME, version=VERSION, score=round(score, 4),
                features=tuple((k, round(v, 5)) for k, v in feats.items()),
            ))
        return out

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=NAME,
            version=VERSION,
            description="GPT-2 token statistics + analytic Fast-DetectGPT criterion.",
            loaded=self.ready(),
            status=self.state.status,
            cost="expensive",
            detail=self.state.detail,
        )

    # --- maths ------------------------------------------------------------------
    def features(self, texts: Sequence[str]) -> list[dict[str, float]]:
        """Features per text; texts with fewer than two tokens get neutral values."""
        counts = [len(self._tok(t, add_special_tokens=False, truncation=True,
                                max_length=self.max_tokens)["input_ids"]) for t in texts]
        keep = [i for i, c in enumerate(counts) if c >= 2]
        neutral = {"log_likelihood": 0.0, "log_rank": 0.0, "entropy": 0.0,
                   "fastdetect_crit": 0.0, "n_tokens": 0.0}
        out: list[dict[str, float]] = [dict(neutral) for _ in texts]
        if keep:
            for i, f in zip(keep, self._features([texts[i] for i in keep]), strict=True):
                out[i] = f
        return out

    def _features(self, texts: Sequence[str]) -> list[dict[str, float]]:
        import torch

        tok, model = self._tok, self._model
        enc = tok(list(texts), return_tensors="pt", padding=True, truncation=True,
                  max_length=self.max_tokens)
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        b, t = ids.shape
        with INFERENCE_LOCK, torch.inference_mode():
            hidden = model.transformer(input_ids=ids, attention_mask=mask).last_hidden_state
            # Position t predicts token t+1; keep pairs where both are real tokens.
            valid = (mask[:, 1:] * mask[:, :-1]).bool()
            h = hidden[:, :-1][valid]  # [M, H]
            labels = ids[:, 1:][valid]  # [M]
            owner = torch.arange(b, device=ids.device).unsqueeze(1).expand(b, t - 1)[valid]
            sums = torch.zeros(b, 5, dtype=torch.float32, device=ids.device)
            for i in range(0, h.shape[0], self.vocab_chunk):
                logits = model.lm_head(h[i:i + self.vocab_chunk]).float()
                lp = torch.log_softmax(logits, dim=-1)
                ll = lp.gather(-1, labels[i:i + self.vocab_chunk].unsqueeze(-1)).squeeze(-1)
                rank = (lp > ll.unsqueeze(-1)).sum(-1).float() + 1.0
                p = lp.exp()
                mu = (p * lp).sum(-1)
                var = (p * lp.square()).sum(-1) - mu.square()
                cols = torch.stack([ll, rank.log(), -mu, mu, var], dim=-1)
                sums.index_add_(0, owner[i:i + self.vocab_chunk], cols)
                del logits, lp, p
            counts = valid.sum(1).float()
            sums = sums.cpu().tolist()
            counts = counts.cpu().tolist()
        results = []
        for (s_ll, s_lr, s_ent, s_mu, s_var), n in zip(sums, counts, strict=True):
            n = max(n, 1.0)
            crit = (s_ll - s_mu) / math.sqrt(s_var) if s_var > 0 else 0.0
            results.append({
                "log_likelihood": s_ll / n,
                "log_rank": s_lr / n,
                "entropy": s_ent / n,
                "fastdetect_crit": crit,
                "n_tokens": n + 1,
            })
        return results


def _default_raw_score(feats: dict[str, float]) -> float:
    # Used only if the calibration has no entry for this detector.
    return 1.0 / (1.0 + math.exp(-1.6 * (feats["fastdetect_crit"] - 2.3)))
