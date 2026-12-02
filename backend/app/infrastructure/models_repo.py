"""ModelRepository — resolves where model weights and artifacts live.

* `artifacts_dir`: small versioned artifacts bundled with the app.
* `models_dir`: large weights + calibration, configurable via `MODELS_DIR`
  (see infrastructure/settings.py). May be absent (external drive unplugged):
  every lookup then returns None and the app runs on the Lite detectors.

Lookups are offline-only: we read the Hugging Face cache layout directly and
never download.
"""

from __future__ import annotations

import os
from pathlib import Path

from app.infrastructure.settings import Settings, get_settings


class ModelRepository:
    def __init__(
        self,
        artifacts_dir: Path | None = None,
        models_dir: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        s = settings or get_settings()
        self.artifacts_dir = artifacts_dir or s.artifacts_dir
        self.models_dir = models_dir or s.models_dir

    def path(self, *parts: str) -> Path:
        return self.artifacts_dir.joinpath(*parts)

    @property
    def available(self) -> bool:
        return self.models_dir.is_dir()

    @property
    def hf_cache_dir(self) -> Path:
        return self.models_dir / "hf_cache" / "hub"

    @property
    def calibration_dir(self) -> Path:
        return self.models_dir / "calibration"

    def hf_snapshot(self, repo_id: str) -> Path | None:
        """Local snapshot folder for a Hugging Face repo, or None if not cached."""
        root = self.hf_cache_dir / ("models--" + repo_id.replace("/", "--"))
        if not root.is_dir():
            return None
        ref = root / "refs" / "main"
        snaps = root / "snapshots"
        if ref.is_file():
            candidate = snaps / ref.read_text().strip()
            if candidate.is_dir():
                return candidate
        if snaps.is_dir():
            dirs = sorted((p for p in snaps.iterdir() if p.is_dir()),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            if dirs:
                return dirs[0]
        return None

    def calibration_file(self, version: str | None = None) -> Path | None:
        if not self.calibration_dir.is_dir():
            return None
        if version:
            f = self.calibration_dir / version / "calibration.json"
            return f if f.is_file() else None
        versions = sorted(
            (p for p in self.calibration_dir.iterdir()
             if (p / "calibration.json").is_file()),
            key=lambda p: p.name,
        )
        return versions[-1] / "calibration.json" if versions else None

    def configure_hf_env(self) -> None:
        """Point transformers at our cache and forbid network access."""
        os.environ.setdefault("HF_HUB_CACHE", str(self.hf_cache_dir))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
