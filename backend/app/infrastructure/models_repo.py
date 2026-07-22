"""ModelRepository — resolves where versioned model artifacts live.

In development that's `backend/artifacts/`. In the packaged app it's the Tauri
bundle's resource dir (passed via the ARTIFACTS_DIR env var by the Rust shell).
Detectors ask the repository for their artifact paths; loading/caching of the
actual weights is each detector's concern.
"""

from __future__ import annotations

import os
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[2] / "artifacts"


class ModelRepository:
    def __init__(self, artifacts_dir: Path | None = None) -> None:
        env = os.environ.get("ARTIFACTS_DIR")
        self.artifacts_dir = artifacts_dir or (Path(env) if env else _DEFAULT)

    def path(self, *parts: str) -> Path:
        return self.artifacts_dir.joinpath(*parts)
