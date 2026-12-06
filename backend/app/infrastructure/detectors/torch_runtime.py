"""Shared lazy PyTorch plumbing for the heavy detectors.

torch/transformers are an optional extra (`pip install .[transformers]`); they are
imported only inside `load()`, so the Lite tier starts without them.
"""

from __future__ import annotations

import threading
import time
from typing import Any

# One forward pass at a time across all models: MPS/CPU are shared, and
# interleaving two models' kernels only adds memory pressure.
INFERENCE_LOCK = threading.Lock()


def pick_device(preference: str = "auto") -> tuple[str, Any]:
    """('mps', torch.float16) when available (or requested), else ('cpu', torch.float32)."""
    import torch

    pref = preference.lower()
    if pref in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


class LoadState:
    """Thread-safe lifecycle shared by the heavy detectors."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status = "not_loaded"  # not_loaded | loading | ready | unavailable | failed
        self.detail = ""
        self.load_seconds: float | None = None
        self._t0 = 0.0

    def begin(self) -> bool:
        with self._lock:
            if self.status in ("loading", "ready"):
                return False
            self.status, self.detail, self._t0 = "loading", "", time.perf_counter()
            return True

    def finish(self, status: str, detail: str = "") -> None:
        with self._lock:
            self.status, self.detail = status, detail
            if status == "ready":
                self.load_seconds = round(time.perf_counter() - self._t0, 2)
                self.detail = detail or f"loaded in {self.load_seconds}s"
