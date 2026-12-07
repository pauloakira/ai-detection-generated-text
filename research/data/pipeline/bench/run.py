"""Benchmark runner: shared steps (used by modal_app.py) and the local CLI (Mac, no Modal).

    # local sample on the Mac (MPS); reads the published calibration and weights on the SSD
    python -m pipeline.bench.run local --calibration 2026.12.2 --sample 20000
    # rebuild the report from saved scores (any run directory, local or fetched from Modal)
    python -m pipeline.bench.run report --run-dir <dir>
    # RAID leaderboard file from a run that scored raid_test (written, never submitted)
    python -m pipeline.bench.run raid-predictions --run-dir <dir> [--out predictions.json]
    # parity: max |difference| of the fused score between two runs on shared texts
    python -m pipeline.bench.run compare <run-dir-a> <run-dir-b>

Run directory layout (no text is ever written, only ids, metadata and scores):
    meta.json                     calibration, sources, sample sizes, timing
    scores/<bench>/part-*.parquet per-text scores (pipeline.bench.score.score_texts)
Reports go to research/data/reports/bench_<run_id>.{json,md} (small, committable).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import pandas as pd

from . import data, metrics
from .score import Calibration, score_texts

INDEPENDENCE = {
    "mage": {
        "modernbert": "NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection "
                      "was trained on MAGE (model card); our fine-tune starts from it",
        "maps_fusion_thresholds": "NOT independent: MAGE train is in our training split, MAGE "
                                  "valid in our calibration split; only MAGE test + OOD files "
                                  "are scored here, and exact/near duplicates are flagged",
    },
    "raid_slice": {
        "modernbert": "base checkpoint independent (MAGE only); our fine-tune saw RAID train "
                      "abstracts from our train split, which this slice excludes",
        "maps_fusion_thresholds": "RAID train abstracts were in our training data; this slice "
                                  "keeps abstracts only from sources in our test split, and all "
                                  "other RAID domains, which we never used",
    },
    "raid_test": {
        "modernbert": "base checkpoint independent; fine-tune saw RAID train abstracts",
        "maps_fusion_thresholds": "RAID test uses different source texts but the same domains and "
                                  "generators as RAID train; the abstracts domain is in-distribution "
                                  "for us, other domains are not",
    },
    "detectrl": {
        "modernbert": "independent of DetectRL (base trained on MAGE; fine-tune on our train split)",
        "maps_fusion_thresholds": "DetectRL itself was never used. DetectRL-X (same authors, "
                                  "newer generators) is in our evaluation splits, and half of its "
                                  "unseen-domain human texts chose the 2026.12.2 thresholds "
                                  "(calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also "
                                  "occur in MAGE, so the duplicate check matters here",
    },
}


def run_dir_default(run_id: str) -> Path:
    from ..paths import SSD
    return SSD / "bench" / "runs" / run_id


def prepare(bench: str, cache: Path, sample: int | None, leak_index: Path | None,
            raid_files: int = 10, log=print) -> pd.DataFrame:
    t0 = time.time()
    kw = {"files": raid_files} if bench == "raid_slice" else {}
    d = data.load(bench, cache, sample=sample, **kw)
    if leak_index is not None and Path(leak_index).exists():
        from .leak import LeakIndex
        idx = LeakIndex.load(Path(leak_index))
        d = pd.concat([d, idx.check_texts(d.text)], axis=1)
    log(f"[bench] prepared {bench}: {len(d)} rows, {d.text_sha1.nunique()} unique texts "
        f"({time.time() - t0:.0f}s)")
    return d


def save_part(scores: pd.DataFrame, run_dir: Path, bench: str, part: int) -> Path:
    p = run_dir / "scores" / bench / f"part-{part:04d}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    assert "text" not in scores.columns
    scores.to_parquet(p, index=False)
    return p


def load_scores(run_dir: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for b in sorted((run_dir / "scores").glob("*")):
        parts = sorted(b.glob("part-*.parquet"))
        if parts:
            d = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
            out[b.name] = d[d.get("done", True) != False].drop_duplicates("text_id")  # noqa: E712
    return out


def report(run_dir: Path, cal: Calibration | None = None, out_dir: Path | None = None,
           predictions: bool = True) -> tuple[Path, Path]:
    """Evaluate a run directory; write bench_<run_id>.{json,md} to out_dir (default: the repo's
    reports/) and, if raid_test was scored, raid_predictions.json into the run directory."""
    meta = json.loads((run_dir / "meta.json").read_text())
    if cal is not None:
        ours = {f: cal.thresholds[f] for f in (0.01, 0.05)}
    else:
        ours = {float(k): v for k, v in meta["thresholds_ours"].items()}
    scores = load_scores(run_dir)
    res = metrics.evaluate(scores, ours, INDEPENDENCE)
    res["meta"] = meta
    if predictions and "raid_test" in scores:
        res["raid_predictions"] = metrics.raid_predictions(
            scores["raid_test"], run_dir / "raid_predictions.json")
    if out_dir is None:
        from ..paths import REPORTS
        out_dir = REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)
    j, m = out_dir / f"bench_{meta['run_id']}.json", out_dir / f"bench_{meta['run_id']}.md"
    j.write_text(json.dumps(res, indent=1, default=str))
    m.write_text(metrics.markdown(res, meta))
    print(f"[bench] report -> {m}")
    return j, m


def write_meta(run_dir: Path, run_id: str, mode: str, cal: Calibration, extra: dict) -> dict:
    meta = {"run_id": run_id, "mode": mode, "calibration": cal.version,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "thresholds_ours": {str(k): v for k, v in cal.thresholds.items()},
            "modernbert": {k: cal.raw["detectors"]["modernbert"].get(k)
                           for k in ("model", "model_sha256", "base_model", "base_revision")},
            "gpt2": {k: cal.raw["detectors"]["lm_features_gpt2"].get(k) for k in ("model", "revision")},
            "sources": data.provenance(), **extra}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def local(a: argparse.Namespace) -> None:
    from ..paths import PUBLISHED, SSD, setup_hf_env
    from .score import ModelFeatures

    setup_hf_env(offline=False)
    run_id = a.run_id or f"local-{a.calibration}-{dt.datetime.now():%Y%m%d-%H%M}"
    run_dir = a.run_dir or run_dir_default(run_id)
    cal = Calibration(PUBLISHED / a.calibration)
    benches = a.benches.split(",")
    per = max(1, a.sample // len(benches))
    feats = ModelFeatures(cal, SSD, device=a.device)
    leak = a.leak_index or SSD / "bench" / "leak_index.npz"
    timing = {}
    for b in benches:
        d = prepare(b, a.cache or SSD / "bench_cache", per, leak if leak.exists() else None,
                    raid_files=a.raid_files)
        t0 = time.time()
        s = score_texts(d.drop(columns=["text_sha1"]), cal, feats)
        dt_s = time.time() - t0
        timing[b] = {"rows": len(d), "unique_texts": int(d.text_sha1.nunique()),
                     "seconds": round(dt_s, 1),
                     "texts_per_s": round(d.text_sha1.nunique() / max(dt_s, 1e-9), 2)}
        save_part(s, run_dir, b, 0)
        print(f"[bench] {b}: {timing[b]}")
    write_meta(run_dir, run_id, "local", cal, {
        "sample_per_bench": per, "device": feats.dev, "timing": timing,
        "leak_index": str(leak) if leak.exists() else None})
    report(run_dir, cal)


def compare(a_dir: Path, b_dir: Path) -> dict:
    A, B = load_scores(a_dir), load_scores(b_dir)
    out = {}
    for bench in set(A) & set(B):
        m = A[bench].merge(B[bench], on="text_id", suffixes=("_a", "_b"))
        d = (m.fused_a - m.fused_b).abs()
        out[bench] = {"n_shared": int(len(m)), "max_abs_diff": float(d.max()) if len(d) else None,
                      "mean_abs_diff": float(d.mean()) if len(d) else None,
                      "band_agreement": float((m.band_a == m.band_b).mean()) if len(m) else None}
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("local", help="score a small sample on this machine (no Modal)")
    lo.add_argument("--calibration", required=True)
    lo.add_argument("--sample", type=int, default=20000, help="texts in total, split over benches")
    lo.add_argument("--benches", default="mage,detectrl,raid_slice")
    lo.add_argument("--raid-files", type=int, default=1,
                    help="RAID train parquet files to download for raid_slice (240 MB each)")
    lo.add_argument("--device", choices=["mps", "cpu", "cuda"])
    lo.add_argument("--cache", type=Path)
    lo.add_argument("--leak-index", type=Path)
    lo.add_argument("--run-id")
    lo.add_argument("--run-dir", type=Path)
    r = sub.add_parser("report")
    r.add_argument("--run-dir", type=Path, required=True)
    p = sub.add_parser("raid-predictions")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--score", default="fused")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    a = ap.parse_args()
    if a.cmd == "local":
        local(a)
    elif a.cmd == "report":
        report(a.run_dir)
    elif a.cmd == "raid-predictions":
        s = load_scores(a.run_dir)
        if "raid_test" not in s:
            raise SystemExit("this run did not score raid_test")
        print(metrics.raid_predictions(s["raid_test"], a.out or a.run_dir / "raid_predictions.json",
                                       a.score))
    else:
        compare(a.a, a.b)


if __name__ == "__main__":
    main()
