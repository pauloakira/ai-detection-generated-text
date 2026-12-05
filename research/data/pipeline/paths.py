"""Filesystem locations. Everything large lives on the external SSD (path contains a space)."""
from __future__ import annotations

import os
from pathlib import Path

SSD = Path(os.environ.get("AIDETECT_DATA_ROOT", "/Volumes/External SSD/_ai_data"))
HF_CACHE = SSD / "hf_cache"
DATASETS = SSD / "datasets"
RAW = DATASETS / "raw"          # untouched downloads (outside the HF cache)
DOCS = DATASETS / "docs"        # one compact parquet per source, unified schema
WINDOWS = DATASETS / "windows"  # normalised windows + split assignment
FEATURES = DATASETS / "features"
# train/evaluate write here; the app loads the last directory (by name) under PUBLISHED, so
# only a validated version is ever copied there (pipeline.publish).
CALIBRATION = DATASETS / "staging_calibration"
PUBLISHED = SSD / "calibration"

REPO_DATA = Path(__file__).resolve().parents[1]
MANIFESTS = REPO_DATA / "manifests"
REPORTS = REPO_DATA / "reports"


def setup_hf_env(offline: bool = True) -> None:
    os.environ.setdefault("HF_HOME", str(HF_CACHE))
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def ensure_dirs() -> None:
    for p in (RAW, DOCS, WINDOWS, FEATURES, CALIBRATION, MANIFESTS, REPORTS):
        p.mkdir(parents=True, exist_ok=True)
