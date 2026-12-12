"""Re-score the benchmarks offline under a calibration whose fusion uses ModernBERT only.

    python -m pipeline.bench.rescore --calibration-dir <dir> [--leak-index PATH] [--run-id ID]

Reads the per-window ModernBERT logits and heuristic scores of pipeline.bench.logits, applies
the calibration's ModernBERT map and fusion window by window, and takes the mean over each
text's windows, as pipeline.bench.score does. No model runs, so it costs nothing. Leak flags are
recomputed against --leak-index (the benchmark texts are re-read from the local cache for that).
Writes a run directory (scores only, no text) and reports/bench_<run_id>.{json,md}.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import SSD
from ..textnorm import normalise
from . import data, run
from .logits import OUT as LOGITS


def sig(x):
    return 1 / (1 + np.exp(-x))


def window_scores(cal: dict, w: pd.DataFrame) -> pd.DataFrame:
    fu = cal["fusion"]
    if fu["detectors"] != ["modernbert"]:
        raise SystemExit(f"offline re-score needs a ModernBERT-only fusion, got {fu['detectors']}")
    m = cal["detectors"]["modernbert"]
    p = sig(m["intercept"] + m["coef"][0] * (w.logit.values - m["scaler"]["mean"][0])
            / m["scaler"]["std"][0])
    return pd.DataFrame({"text_sha1": w.text_sha1.values, "p_modernbert": p,
                         "p_heuristic_baseline": w.heuristic.values,
                         "p_fused": sig(fu["intercept"] + fu["coef"][0] * p)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration-dir", type=Path, required=True)
    ap.add_argument("--leak-index", type=Path, default=SSD / "bench" / "leak_index_2026.12.3.npz")
    ap.add_argument("--benches", default="detectrl,mage,raid_slice")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--logits-dir", type=Path, default=LOGITS,
                    help="per-window logits (default: the 2026.12.2 weights' logits)")
    ap.add_argument("--meta-run", default="",
                    help="take text ids, labels and leak flags from this earlier run of the same "
                         "benchmarks instead of re-reading the texts (light; same leak index)")
    a = ap.parse_args()
    cal = json.loads((a.calibration_dir / "calibration.json").read_text())
    run_id = a.run_id or f"offline-{cal['version']}"
    run_dir = run.run_dir_default(run_id)
    ours = {round(o["target_fpr"], 4): float(o["threshold"]) for o in cal["operating_points"]}
    for bench in a.benches.split(","):
        src = a.logits_dir / bench
        parts = sorted((src / "windows").glob("part-*.parquet"))
        w = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        ws = window_scores(cal, w)
        g = ws.groupby("text_sha1")
        per = g[["p_modernbert", "p_heuristic_baseline", "p_fused"]].mean().rename(
            columns={"p_fused": "fused"})
        per["fused_max"] = g.p_fused.max()
        per["n_windows"] = g.size()
        if a.meta_run:
            d = pd.read_parquet(run.run_dir_default(a.meta_run) / "scores" / bench)
            d = d[["bench", "text_id", "label", "generator", "domain", "attack", "subset",
                   "bench_split", "text_sha1", "leak_exact", "leak_near", "leak_split",
                   "n_words"]]
        else:
            d = run.prepare(bench, SSD / "bench_cache", None, a.leak_index)
            d["n_words"] = d.text.map(lambda t: len(normalise(t).split()))
            d = d.drop(columns="text")
        d = d.merge(per, left_on="text_sha1", right_index=True, how="left")
        d["p_lm_features_gpt2"] = np.nan
        d["p_classical_tfidf"] = np.nan
        d["done"] = True
        n_texts = d.text_sha1.nunique()
        print(f"[rescore] {bench}: {len(w)} windows, {per.shape[0]} of {n_texts} texts scored",
              flush=True)
        run.save_part(d, run_dir, bench, 0)
    meta = {"run_id": run_id, "mode": "offline re-score (ModernBERT logits from "
                                       "pipeline.bench.logits, no model run)",
            "calibration": cal["version"], "calibration_dir": str(a.calibration_dir),
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "thresholds_ours": {str(k): v for k, v in ours.items()},
            "modernbert": {k: cal["detectors"]["modernbert"].get(k)
                           for k in ("model", "model_sha256", "base_model", "base_revision")},
            "leak_index": str(a.leak_index), "sources": data.provenance()}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    run.report(run_dir, predictions=False)


if __name__ == "__main__":
    main()
