"""Runtime settings, read once from the environment.

| Env var               | Meaning                                                    |
|-----------------------|------------------------------------------------------------|
| `MODELS_DIR`          | Root for model weights + calibration. Default: the OS      |
|                       | app-data dir (`~/Library/Application Support/<id>/models`  |
|                       | on macOS, `$XDG_DATA_HOME/<id>/models` on Linux). Dev      |
|                       | machine: `/Volumes/External SSD/_ai_data` (quote it).      |
| `ARTIFACTS_DIR`       | Small bundled artifacts (default `backend/artifacts`).     |
| `DEVICE`              | `auto` (MPS fp16 if available, else CPU fp32), `cpu`, `mps`.|
| `LOAD_MODELS`         | `0` disables background loading of heavy models (Lite).    |
| `CALIBRATION_VERSION` | Pin a calibration folder instead of the newest.            |
| `INFERENCE_BATCH`     | Windows per forward pass (default 8).                      |
| `MAX_UPLOAD_MB`       | Upload cap for /documents/analyze (default 50).            |

Layout under MODELS_DIR:
    hf_cache/hub/models--<org>--<name>/snapshots/<rev>/   (Hugging Face cache)
    calibration/<version>/calibration.json
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

APP_ID = "com.pauloakira.aitextdetector"
DEV_MODELS_DIR = "/Volumes/External SSD/_ai_data"
_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def default_models_dir() -> Path:
    home = Path.home()
    if sys.platform == "darwin":
        base = home / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", home / ".local" / "share"))
    return base / APP_ID / "models"


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    artifacts_dir: Path
    device: str = "auto"
    load_models: bool = True
    calibration_version: str | None = None
    # Staging (testing a candidate without touching MODELS_DIR's live folders):
    calibration_file: Path | None = None  # one calibration.json, overrides the folder scan
    encoder_model_dir: Path | None = None  # ModernBERT folder, overrides the calibration's
    inference_batch: int = 8
    max_upload_bytes: int = 50 * 1024 * 1024

    @staticmethod
    def from_env() -> Settings:
        env = os.environ
        return Settings(
            models_dir=Path(env["MODELS_DIR"]).expanduser() if env.get("MODELS_DIR")
            else default_models_dir(),
            artifacts_dir=Path(env["ARTIFACTS_DIR"]) if env.get("ARTIFACTS_DIR")
            else _BACKEND_ROOT / "artifacts",
            device=env.get("DEVICE", "auto").lower(),
            load_models=env.get("LOAD_MODELS", "1").lower() not in ("0", "false", "no"),
            calibration_version=env.get("CALIBRATION_VERSION") or None,
            calibration_file=Path(env["CALIBRATION_FILE"]).expanduser()
            if env.get("CALIBRATION_FILE") else None,
            encoder_model_dir=Path(env["ENCODER_MODEL_DIR"]).expanduser()
            if env.get("ENCODER_MODEL_DIR") else None,
            inference_batch=max(1, int(env.get("INFERENCE_BATCH", "8"))),
            max_upload_bytes=int(float(env.get("MAX_UPLOAD_MB", "50")) * 1024 * 1024),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
