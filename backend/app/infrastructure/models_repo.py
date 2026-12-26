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
from pathlib import Path, PurePosixPath, PureWindowsPath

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

    def local_path(self, relative: str) -> Path:
        """`relative` resolved inside MODELS_DIR. Raises ValueError for absolute paths,
        `..` segments, or anything (symlinks included) that lands outside MODELS_DIR."""
        if (not relative or PurePosixPath(relative).is_absolute()
                or PureWindowsPath(relative).is_absolute() or relative.startswith(("~", "\\"))):
            raise ValueError(f"{relative!r} must be a path relative to MODELS_DIR")
        if ".." in PurePosixPath(relative.replace("\\", "/")).parts:
            raise ValueError(f"{relative!r} must not contain '..'")
        root = self.models_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{relative!r} resolves outside MODELS_DIR")
        return path

    def calibration_files(self, version: str | None = None,
                          file: Path | None = None) -> list[Path]:
        """Every available calibration.json (or just the pinned version's, or `file`)."""
        if file is not None:
            return [file]  # a missing file is reported by the loader, not skipped
        if not self.calibration_dir.is_dir():
            return []
        names = [version] if version else [p.name for p in self.calibration_dir.iterdir()]
        files = (self.calibration_dir / n / "calibration.json" for n in names)
        return sorted(f for f in files if f.is_file())

    def configure_hf_env(self) -> None:
        """Point transformers at our cache and forbid network access."""
        os.environ.setdefault("HF_HUB_CACHE", str(self.hf_cache_dir))
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
