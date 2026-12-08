"""Threshold rules for a ModernBERT-only calibration, side by side (2026.12.3 decision aid).

    python -m pipeline.bench.threshold_options [--version 2026.12.3] [--run-id offline-2026.12.3]

Every rule chooses its thresholds on our calibration human windows only (scores.parquet of the
staged version). The held-out new-genre humans (split test_x) and the benchmarks (independent
view of a pipeline.bench.rescore run, per-text mean score) only evaluate them.
Writes reports/bench_threshold_options_<version>.md.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ..paths import CALIBRATION, REPORTS
from ..train import threshold_at_fpr
from . import metrics, run

FPRS = (0.01, 0.05)


def rules(sc: pd.DataFrame) -> dict[str, dict[float, float]]:
    target = sc.register.isin(["academic", "informal"]) & (sc.attack == "none")
    ch = sc[((sc.split == "calib") & (sc.label == 0) & target) |
            (sc.split.isin(["calib_ood", "calib_x"]) & (sc.label == 0))].copy()
    ch["pool"] = np.select([ch.split == "calib_ood", ch.split == "calib_x"],
                           ["unfamiliar", "new_genres"], ch.register)
    old = ch[ch.pool != "new_genres"]
    strict = lambda d, f: max(threshold_at_fpr(g.fused.values, f) for _, g in d.groupby("pool"))  # noqa: E731
    return {
        "A: stricter of 4 pools (staged 2026.12.3)": {f: strict(ch, f) for f in FPRS},
        "B: stricter of 3 pools (2026.12.2 rule, no new genres)": {f: strict(old, f) for f in FPRS},
        "C: all calibration humans pooled": {f: threshold_at_fpr(ch.fused.values, f) for f in FPRS},
    }


def _r(x: pd.Series, t: float) -> str:
    return f"{(x >= t).mean():.1%}" if len(x) else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="2026.12.3")
    ap.add_argument("--run-id", default="offline-2026.12.3")
    a = ap.parse_args()
    sc = pd.read_parquet(CALIBRATION / a.version / "scores.parquet")
    tx = sc[sc.split == "test_x"]
    S = run.load_scores(run.run_dir_default(a.run_id))
    head = ["rule", "thresholds 1 % / 5 %", "held-out new genres: human FPR",
            "of which webtext", "of which SEO"]
    benches = list(S)
    L = [f"# Threshold options for {a.version} (ModernBERT-only fusion)\n",
         "Thresholds come from our calibration humans only; the held-out new-genre humans and "
         "the benchmarks (independent view, per-text mean score) only evaluate them. Each cell is "
         "1 % point / 5 % point. Benchmark cells: TPR, then clean-human FPR.\n",
         "| " + " | ".join(head + benches) + " |", "|" + "---|" * (len(head) + len(benches))]
    for name, th in rules(sc).items():
        t1, t5 = th[0.01], th[0.05]
        cells = [name, f"{t1:.4f} / {t5:.4f}", f"{_r(tx.fused, t1)} / {_r(tx.fused, t5)}"]
        for dom in ("drlx:webtext", "drlx:seo"):
            g = tx[tx.domain == dom].fused
            cells.append(f"{_r(g, t1)} / {_r(g, t5)}")
        for b in benches:
            d = S[b]
            d = d[~d.leak_split.isin(metrics.LEAK_SPLITS) & d.fused.notna()]
            ai, hu = d[d.label == 1].fused, d[(d.label == 0) & (d.attack == "none")].fused
            cells.append(f"TPR {_r(ai, t1)} / {_r(ai, t5)}; FPR {_r(hu, t1)} / {_r(hu, t5)}")
        L.append("| " + " | ".join(cells) + " |")
    out = REPORTS / f"bench_threshold_options_{a.version}.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
