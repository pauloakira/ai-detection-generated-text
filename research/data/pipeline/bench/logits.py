"""Per-window raw scores for the benchmarks, so any later calibration is applied offline.

    python -m pipeline.bench.logits --benches detectrl,mage,raid_slice [--sample N]

Scores every scorable window of every unique benchmark text with the ModernBERT fine-tune
(raw logit = logits[1] - logits[0], the calibration's input feature) and the backend's
heuristic_baseline. GPT-2 is not run. Writes, under <SSD>/bench/window_logits/<bench>/:
    texts.parquet          one row per benchmark row: ids, labels, metadata, leak flags (no text)
    windows/part-*.parquet text_sha1, win_ix, n_words, logit, heuristic, heuristic_weight
Resumable: finished parts are skipped. No text is written anywhere.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..heuristic import heuristic
from ..paths import PUBLISHED, SSD, setup_hf_env
from .run import prepare
from .score import Calibration, ModelFeatures, split_windows

OUT = SSD / "bench" / "window_logits"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benches", default="detectrl,mage,raid_slice")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--calibration", default="2026.12.2",
                    help="published calibration naming the ModernBERT weights (sha256-checked)")
    ap.add_argument("--chunk", type=int, default=8192, help="windows per saved part")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    setup_hf_env()
    cal = Calibration(PUBLISHED / a.calibration)
    feats = None
    for bench in a.benches.split(","):
        d = prepare(bench, SSD / "bench_cache", a.sample, SSD / "bench" / "leak_index.npz")
        out = a.out / bench
        (out / "windows").mkdir(parents=True, exist_ok=True)
        d.drop(columns="text").to_parquet(out / "texts.parquet", index=False)
        uniq = d.drop_duplicates("text_sha1")[["text_sha1", "text"]].reset_index(drop=True)
        w = split_windows(uniq.text)
        w["text_sha1"] = uniq.text_sha1.values[w.tix.values]
        w["win_ix"] = w.groupby("tix").cumcount()
        print(f"[logits] {bench}: {len(uniq)} texts, {len(w)} windows", flush=True)
        for p, i in enumerate(range(0, len(w), a.chunk)):
            f = out / "windows" / f"part-{p:04d}.parquet"
            if f.exists():
                continue
            c = w.iloc[i:i + a.chunk]
            if feats is None:
                feats = ModelFeatures(cal, SSD, gpt2=False)
            t0 = time.time()
            logit = feats(c.text.tolist())["logit"].values
            h = np.array([heuristic(t) for t in c.text.values])
            pd.DataFrame({"text_sha1": c.text_sha1.values, "win_ix": c.win_ix.values,
                          "n_words": c.n_words.values, "logit": logit,
                          "heuristic": h[:, 0], "heuristic_weight": h[:, 1]}).to_parquet(f, index=False)
            dt = time.time() - t0
            print(f"[logits] {bench} part {p}: {len(c)} windows in {dt:.0f}s "
                  f"({len(c) / dt:.0f}/s)", flush=True)
        print(f"[logits] {bench}: done -> {out}", flush=True)


if __name__ == "__main__":
    main()
