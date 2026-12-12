"""Compare several calibrated models on the same reduced academic sets (docs section 12.7).

    python -m pipeline.bench.compare_reduced --out reports/large_vs_2026.12.4 \
        live=2026.12.4:offline-2026.12.3 recal=2026.12.4-reduced:offline-2026.12.4-reduced \
        vanguard=<version>:<run> plain=<version>:<run>

Each argument is name=calibration:benchmark run. The first is the baseline. Texts listed in
manifests/pretrain_overlap_excluded.csv are dropped, and only texts every model scored are kept.
Reads saved scores only; no model runs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from ..exclude import excluded
from ..paths import CALIBRATION
from . import academic as A

RULE = [("raid_slice", "abstracts"), ("detectrl", "arxiv")]
MIN_AUROC, MIN_TPR = 0.005, 0.03


def paired(d0: pd.DataFrame, d1: pd.DataFrame, t0: float, t1: float, n: int = 1000) -> dict:
    """Differences (new - old) in AUROC and TPR at each model's own threshold, with 95 %
    intervals from resampling unique texts; the same resample for both models. A text repeated
    in the benchmark keeps its number of rows as weight, as in the tables."""
    from sklearn.metrics import roc_auc_score

    m = d0.merge(d1[["text_id", "fused"]], on="text_id", suffixes=("_0", "_1"))
    g = m.groupby("text_sha1").agg(label=("label", "first"), s0=("fused_0", "first"),
                                   s1=("fused_1", "first"), w=("text_id", "size"))
    rng = np.random.default_rng(7)
    h, a = g[g.label == 0], g[g.label == 1]

    def stats(h, a):
        y = np.r_[np.zeros(len(h)), np.ones(len(a))]
        w = np.r_[h.w, a.w]
        return (roc_auc_score(y, np.r_[h.s1, a.s1], sample_weight=w)
                - roc_auc_score(y, np.r_[h.s0, a.s0], sample_weight=w),
                np.average(a.s1 >= t1, weights=a.w) - np.average(a.s0 >= t0, weights=a.w))

    b = np.array([stats(h.iloc[rng.integers(0, len(h), len(h))],
                        a.iloc[rng.integers(0, len(a), len(a))]) for _ in range(n)])
    d = stats(h, a)
    return {k: {"diff": float(d[i]), "ci95": np.quantile(b[:, i], [.025, .975]).tolist()}
            for i, k in enumerate(("auroc", "tpr@0.01"))}


def verdict(d: dict, minimum: float) -> str:
    lo, hi = d["ci95"]
    if lo > 0:
        return "better" if d["diff"] >= minimum else "narrow gain (unproven)"
    if hi < 0:
        return "worse"
    return "no clear difference"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = {m.split("=")[0]: m.split("=")[1].split(":") for m in a.models}
    drop = excluded("raid_slice", "detectrl", "mage")
    own = excluded("own_human")
    runs, th, sc = {}, {}, {}
    for k, (ver, run) in spec.items():
        th[k] = A.thresholds(json.loads(A.cal_path(ver).read_text()))
        runs[k] = {b: d[~d.text_sha1.isin(drop) & d.domain.isin(A.ACADEMIC[b])]
                   for b, d in A.load_bench(run).items()}
        s = pd.read_parquet(CALIBRATION / ver / "scores.parquet")
        sc[k] = s[s.english.astype(bool) & ~s.win_id.isin(own)]
    for b in A.ACADEMIC:
        ids = set.intersection(*(set(r[b].text_id) for r in runs.values()))
        for r in runs.values():
            r[b] = r[b][r[b].text_id.isin(ids)]
    wins = set.intersection(*(set(s.win_id) for s in sc.values()))
    sc = {k: s[s.win_id.isin(wins)] for k, s in sc.items()}
    res = {"models": spec, "thresholds": {k: {str(f): t for f, t in v.items()} for k, v in th.items()},
           "bench": {k: A.bench_rows(runs[k], th[k]) for k in spec},
           "ours": {k: A.ours_rows(sc[k], th[k]) for k in spec},
           "nonacademic": {k: A.ours_nonacademic(sc[k], th[k]) for k in spec}, "paired": {}}
    base = next(iter(spec))
    for b, dm in RULE:
        for k in spec:
            if k == base:
                continue
            x, y = (r[b][(r[b].domain == dm) & ((r[b].label == 1) | (r[b].attack == "none"))]
                    for r in (runs[base], runs[k]))
            p = paired(x, y, th[base][0.01], th[k][0.01])
            p["auroc"]["verdict"] = verdict(p["auroc"], MIN_AUROC)
            p["tpr@0.01"]["verdict"] = verdict(p["tpr@0.01"], MIN_TPR)
            res["paired"].setdefault(f"{b}:{dm}", {})[k] = p
    with open(f"{a.out}.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{a.out}.md", "w") as f:
        f.write(markdown(res))
    print(f"report -> {a.out}.md")


def markdown(res: dict) -> str:
    ks = list(res["models"])
    pc = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    L = ["# Large models against the live one, reduced academic sets", "",
         "Texts found in the Vanguard checkpoint's public training sets are left out for every "
         "model. Models: " + "; ".join(f"**{k}** = `{v[0]}`" for k, v in res["models"].items())
         + ".", "", "## Differences from the first model (paired, 95 % interval)", "",
         "| set | model | AUROC | | TPR @1% | |", "|---|---|---|---|---|---|"]
    for s, r in res["paired"].items():
        for k, p in r.items():
            u, t = p["auroc"], p["tpr@0.01"]
            L.append(f"| {s} | {k} | {u['diff']:+.4f} [{u['ci95'][0]:+.4f}, {u['ci95'][1]:+.4f}] | "
                     f"{u['verdict']} | {100*t['diff']:+.1f} pts [{100*t['ci95'][0]:+.1f}, "
                     f"{100*t['ci95'][1]:+.1f}] | {t['verdict']} |")

    def rows(title: str, get, names) -> None:
        L.extend(["", f"## {title}", "", "| set | humans / AI | metric | " + " | ".join(ks) + " |",
                  "|---|---|---|" + "---|" * len(ks)])
        for n in names:
            v = [get(k, n) for k in ks]
            for m in ("auroc", "tpr@0.01", "fpr@0.01", "tpr@0.05", "fpr@0.05"):
                x = [q.get(m) for q in v]
                if all(q is None for q in x):
                    continue
                L.append(f"| {n} | {v[0]['n_human']} / {v[0]['n_ai']} | {m} | " + " | ".join(
                    ("n/a" if q is None else f"{q:.3f}") if m == "auroc" else pc(q) for q in x)
                    + " |")

    B = res["bench"]
    rows("Benchmarks", lambda k, n: B[k][n]["overall"], list(B[ks[0]]))
    for s in B[ks[0]]:
        for part in ("humans_by_attack", "ai_by_attack", "ai_by_generator", "by_length"):
            if B[ks[0]][s][part]:
                rows(f"{s}: {part}", lambda k, n: B[k][s][part][n], list(B[ks[0]][s][part]))
    for part, t in (("ours", "Our held-out academic text"),
                    ("nonacademic", "Non-academic humans (out of scope)")):
        rows(t, lambda k, n: res[part][k][n],
             [n for n, v in res[part][ks[0]].items() if v["n_human"] + v["n_ai"]])
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
