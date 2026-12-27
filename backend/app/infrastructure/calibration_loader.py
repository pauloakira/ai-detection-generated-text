"""Load `<MODELS_DIR>/calibration/<version>/calibration.json` into the domain
`Calibration`. Never raises: a missing file yields the documented defaults
(`calibrated=False`), and a malformed one yields the defaults plus `error`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from app.domain.calibration import (
    Calibration,
    DetectorCalibration,
    FusionCalibration,
    OperatingPoint,
)
from app.domain.document import WindowConfig
from app.infrastructure.models_repo import ModelRepository

log = logging.getLogger(__name__)


def load_calibration(repo: ModelRepository, version: str | None = None,
                     file: Path | None = None) -> Calibration:
    """`file` (env CALIBRATION_FILE) loads exactly that calibration.json; otherwise
    the newest under <MODELS_DIR>/calibration/ (or the pinned `version`)."""
    loaded: list[tuple[str, str, Calibration]] = []
    errors: list[str] = []
    for path in repo.calibration_files(version, file):
        try:
            data = json.loads(path.read_text())
            cal = parse_calibration(data, base_dir=path.parent)
            loaded.append((str(data.get("created") or ""), path.parent.name, cal))
        except Exception as e:  # noqa: BLE001 — bad artifact must not take the app down
            log.warning("Ignoring calibration %s: %s", path, e)
            errors.append(f"{path.parent.name}: {e}")
    if not loaded:
        return Calibration.default(error="; ".join(errors) or None)
    # Newest by creation time: names do not sort ("pre-localgen" > "2026.12.0").
    cal = max(loaded, key=lambda x: x[:2])[2]
    return replace(cal, error="; ".join(errors) or None)


def _flat(x: Any) -> list[float]:
    if isinstance(x, (int, float)):
        return [float(x)]
    out: list[float] = []
    for v in x:
        out.extend(_flat(v) if isinstance(v, Sequence) else [float(v)])
    return out


def _scalar(x: Any) -> float:
    v = _flat(x)
    if len(v) != 1:
        raise ValueError(f"expected a scalar intercept, got {x!r}")
    return v[0]


def _detector(raw: Mapping[str, Any], base_dir: Path) -> DetectorCalibration:
    if raw.get("joblib_path"):
        p = Path(raw["joblib_path"])
        return DetectorCalibration((), (), (), (), 0.0,
                                   joblib_path=str(p if p.is_absolute() else base_dir / p))
    names = tuple(str(n) for n in raw["features"])
    scaler = raw.get("scaler", {})
    mean = tuple(_flat(scaler.get("mean", [0.0] * len(names))))
    std = tuple(_flat(scaler.get("std", scaler.get("scale", [1.0] * len(names)))))
    logistic = raw.get("logistic", raw)
    coef = tuple(_flat(logistic["coef"]))
    if not (len(names) == len(mean) == len(std) == len(coef)):
        raise ValueError("features, scaler mean/std and coef lengths differ")
    model, sha = raw.get("model"), raw.get("model_sha256")
    k = int(raw["num_labels"]) if raw.get("num_labels") is not None else None
    ai = tuple(int(c) for c in raw["ai_classes"]) if raw.get("ai_classes") is not None else None
    if ai is not None and (not ai or k is None or any(not 0 <= c < k for c in ai)
                           or len(set(ai)) == k):
        raise ValueError(f"ai_classes {list(ai)} do not fit num_labels {k}")
    return DetectorCalibration(names, mean, std, coef, _scalar(logistic["intercept"]),
                               model=str(model) if model else None,
                               model_sha256=str(sha).strip().lower() if sha else None,
                               num_labels=k, ai_classes=ai)


def parse_calibration(data: Mapping[str, Any], base_dir: Path = Path(".")) -> Calibration:
    version = str(data["version"])
    w = data.get("window") or {}
    window = WindowConfig(
        words=int(w.get("words", 400)),
        overlap=int(w.get("overlap", 50)),
        max_tokens=int(w.get("max_tokens", 512)),
        normaliser_version=int(w.get("normaliser_version", 1)),
    )
    if window.normaliser_version not in (1, 2):
        raise ValueError(f"unknown normaliser_version {window.normaliser_version}")
    detectors = {
        name: _detector(raw, base_dir) for name, raw in (data.get("detectors") or {}).items()
    }
    fusion = None
    if f := data.get("fusion"):
        names = tuple(f["detectors"])
        coef = tuple(_flat(f["coef"]))
        if len(names) != len(coef):
            raise ValueError("fusion detectors and coef lengths differ")
        fusion = FusionCalibration(names, coef, _scalar(f["intercept"]))
    ops = tuple(
        OperatingPoint(
            target_fpr=float(o["target_fpr"]),
            threshold=float(o["threshold"]),
            sensitivity=float(o["sensitivity"]),
            specificity=float(o["specificity"]),
            n_human=int(o.get("n_human", 0)),
            n_ai=int(o.get("n_ai", 0)),
        )
        for o in data.get("operating_points") or []
    )
    if not ops:
        raise ValueError("operating_points is empty")
    for o in ops:
        if o.sensitivity + o.specificity <= 1.0:
            raise ValueError(f"operating point at FPR {o.target_fpr} has Se + Sp <= 1")
    cascade = data.get("cascade") or {}
    cascade_detector = cascade.get("detector")
    return Calibration(
        version=version,
        calibrated=True,
        window=window,
        detectors=detectors,
        fusion=fusion,
        operating_points=ops,
        cascade_low=float(cascade.get("low", 0.0)),  # absent → heavy models everywhere
        cascade_high=float(cascade.get("high", 1.0)),
        cascade_detector=str(cascade_detector) if cascade_detector else None,
    )
