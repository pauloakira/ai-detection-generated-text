"""Load calibration.json and check it against the contract; optionally re-score windows.

    python -m pipeline.validate <path/to/calibration.json> [--rescore N]

Exit code 0 = valid. --rescore N recomputes the fused probability for N cached windows from
the JSON parameters + joblib alone (no training code) and compares with scores.parquet.
Pure stdlib for the contract checks; numpy/pandas/joblib only for --rescore.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REQUIRED_DETECTORS = ("lm_features_gpt2", "modernbert", "classical_tfidf")
REQUIRED_FPRS = (0.01, 0.05)


class ContractError(ValueError):
    pass


def _num(x, name: str) -> float:
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        raise ContractError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def _vec(x, name: str, n: int | None = None) -> list[float]:
    if not isinstance(x, list) or not x:
        raise ContractError(f"{name} must be a non-empty list")
    if n is not None and len(x) != n:
        raise ContractError(f"{name} must have length {n}, got {len(x)}")
    return [_num(v, f"{name}[{i}]") for i, v in enumerate(x)]


def validate(cal: dict, base: Path | None = None) -> list[str]:
    """Raise ContractError on the first violation; return a list of warnings."""
    warn: list[str] = []
    for k in ("version", "created", "window", "detectors", "fusion", "operating_points", "eval"):
        if k not in cal:
            raise ContractError(f"missing top-level key {k!r}")
    if not isinstance(cal["version"], str) or not cal["version"]:
        raise ContractError("version must be a non-empty string")
    w = cal["window"]
    for k, v in (("words", 400), ("overlap", 50), ("max_tokens", 512)):
        if w.get(k) != v:
            raise ContractError(f"window.{k} must be {v} (shared contract), got {w.get(k)!r}")

    dets = cal["detectors"]
    for name in REQUIRED_DETECTORS:
        if name not in dets:
            raise ContractError(f"missing detector {name!r}")
    for name in ("lm_features_gpt2", "modernbert"):
        d = dets[name]
        feats = d.get("features")
        if not isinstance(feats, list) or not all(isinstance(f, str) for f in feats) or not feats:
            raise ContractError(f"{name}.features must be a list of names")
        n = len(feats)
        _vec(d.get("scaler", {}).get("mean"), f"{name}.scaler.mean", n)
        std = _vec(d.get("scaler", {}).get("std"), f"{name}.scaler.std", n)
        if any(s <= 0 for s in std):
            raise ContractError(f"{name}.scaler.std must be > 0")
        _vec(d.get("coef"), f"{name}.coef", n)
        _num(d.get("intercept"), f"{name}.intercept")
    tf = dets["classical_tfidf"]
    jl = tf.get("joblib_path")
    if not isinstance(jl, str) or jl.startswith("/") or ".." in Path(jl).parts:
        raise ContractError("classical_tfidf.joblib_path must be a relative path inside the version dir")
    if base is not None and not (base / jl).exists():
        raise ContractError(f"classical_tfidf.joblib not found at {base / jl}")

    fu = cal["fusion"]
    inputs = fu.get("detectors")
    if sorted(inputs or []) != sorted(REQUIRED_DETECTORS):
        raise ContractError(f"fusion.detectors must name the three detectors, got {inputs!r}")
    _vec(fu.get("coef"), "fusion.coef", len(inputs))
    _num(fu.get("intercept"), "fusion.intercept")

    ops = cal["operating_points"]
    if not isinstance(ops, list):
        raise ContractError("operating_points must be a list")
    seen = set()
    for i, o in enumerate(ops):
        for k in ("target_fpr", "threshold", "sensitivity", "specificity", "n_human", "n_ai"):
            if k not in o:
                raise ContractError(f"operating_points[{i}] missing {k!r}")
        t = _num(o["target_fpr"], "target_fpr")
        thr = _num(o["threshold"], "threshold")
        if not 0 <= thr <= 1.0000001:
            raise ContractError(f"operating_points[{i}].threshold is a fused probability; "
                                f"got {thr}")
        for k in ("sensitivity", "specificity"):
            v = _num(o[k], k)
            if not 0 <= v <= 1:
                raise ContractError(f"operating_points[{i}].{k} out of [0,1]")
        for k in ("n_human", "n_ai"):
            if not isinstance(o[k], int) or o[k] <= 0:
                raise ContractError(f"operating_points[{i}].{k} must be a positive int")
        if o["sensitivity"] + o["specificity"] <= 1:
            warn.append(f"op {t}: sensitivity + specificity <= 1; Rogan-Gladen is undefined")
        seen.add(round(t, 6))
    for t in REQUIRED_FPRS:
        if round(t, 6) not in seen:
            raise ContractError(f"operating point for target_fpr={t} missing")
    if not cal["eval"]:
        warn.append("eval summary is empty (run pipeline.evaluate)")
    return warn


def rescore(path: Path, n: int) -> float:
    import joblib
    import numpy as np
    import pandas as pd

    from .features import load
    from .paths import WINDOWS

    cal = json.loads(path.read_text())
    sc = pd.read_parquet(path.parent / "scores.parquet").sample(n, random_state=0)
    win = pd.read_parquet(WINDOWS / "windows.parquet", columns=["win_id", "text"])
    df = sc[["win_id", "fused"]].merge(win, on="win_id").merge(load("gpt2"), on="win_id") \
        .merge(load("modernbert_ft" if cal["detectors"]["modernbert"].get("model_sha256")
                    else "modernbert"), on="win_id")

    df["log_likelihood"] = -df["log_ppl"]
    df["logit"] = df["logit_1_minus_0"]

    def dense(d: dict) -> np.ndarray:
        x = (df[d["features"]].values - np.array(d["scaler"]["mean"])) / np.array(d["scaler"]["std"])
        return 1 / (1 + np.exp(-(x @ np.array(d["coef"]) + d["intercept"])))

    det = cal["detectors"]
    logits = {
        "lm_features_gpt2": dense(det["lm_features_gpt2"]),
        "modernbert": dense(det["modernbert"]),
        "classical_tfidf": joblib.load(path.parent / det["classical_tfidf"]["joblib_path"])
        .predict_proba(df.text.values)[:, 1],
    }
    z = cal["fusion"]["intercept"] + sum(c * logits[k] for c, k in
                                         zip(cal["fusion"]["coef"], cal["fusion"]["detectors"]))
    p = 1 / (1 + np.exp(-z))
    return float(np.abs(p - df.fused.values).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--rescore", type=int, default=0)
    a = ap.parse_args()
    try:
        cal = json.loads(a.path.read_text())
        warns = validate(cal, a.path.parent)
    except (ContractError, json.JSONDecodeError, OSError) as e:
        print(f"INVALID: {e}")
        return 1
    for w in warns:
        print(f"warning: {w}")
    print(f"OK: {a.path} (version {cal['version']})")
    for o in cal["operating_points"]:
        print(f"  target FPR {o['target_fpr']:.0%}: threshold {o['threshold']:.4f}, "
              f"sensitivity {o['sensitivity']:.3f}, specificity {o['specificity']:.3f} "
              f"(n_ai={o['n_ai']}, n_human={o['n_human']})")
    if a.rescore:
        err = rescore(a.path, a.rescore)
        print(f"  rescore of {a.rescore} windows from JSON + joblib: max |dp| = {err:.2e}")
        if err > 1e-6:
            print("INVALID: rescored probabilities disagree with scores.parquet")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
