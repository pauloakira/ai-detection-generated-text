"""Choose between weight mixes and training variants (docs section 13.1). Light: saved scores only.

    python -m pipeline.robust choose NAME [NAME ...] [--out reports/robust_choose]

Calibrates each variant as 2026.12.4 was (same rows, same thresholds rule, via pipeline.train's own
functions), reads its scores on the "choose" half of the benchmarks and applies the fixed rule.
`LIVE` (the saved scores and published thresholds of 2026.12.4) is always the first row.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .paths import DATASETS, SSD, WINDOWS

SCORES = SSD / "bench" / "robust"
SPLIT = SSD / "bench" / "robust_split.parquet"
LIVE = "2026.12.4"
LIVE_RUN = "offline-2026.12.3"
POLISH_MAX = 0.062
SETS = [("raid_slice", "abstracts"), ("detectrl", "arxiv")]


def own_windows(windows, datasets) -> pd.DataFrame:
    """Our windows to score, without the fine-tuning rows. part "cal": the rows that fit the score
    map (train split, never fine-tuned on) and the human rows that set the thresholds."""
    from .train import ood_role

    w = pd.read_parquet(windows / "windows_reduced.parquet")
    roles = pd.read_parquet(datasets / "finetune_reduced" / "ft_roles.parquet")
    w = w[~w.win_id.isin(roles.win_id[roles.role == "ft"])]
    human = (w.label == 0) & (w.attack == "none") & w.academic
    ood = human & (w.split == "unseen_domain") & (w.group_id.map(ood_role) == "calib")
    cal = (w.split == "train") | (human & (w.split == "calib")) | ood
    return w.assign(part=np.where(cal, "cal", "final"))[["win_id", "part", "text"]]


def cal_table() -> pd.DataFrame:
    from .lang import is_english

    ids = own_windows(WINDOWS, DATASETS)
    w = pd.read_parquet(WINDOWS / "windows_reduced.parquet").reset_index(names="order")
    w = w[w.win_id.isin(ids.win_id[ids.part == "cal"])]
    return w.assign(english=w.text.map(is_english), ft_seen=False).drop(columns="text")


def calibrate(cal: pd.DataFrame, logit: pd.Series) -> dict:
    """Score map, fusion map and thresholds as pipeline.train.main --threshold-scope academic
    --ood-calib --fusion-detectors modernbert fits them."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    from .train import TARGET_FPRS, fit_modernbert, sigmoid, threshold_at_fpr

    d = cal.assign(logit=cal.win_id.map(logit))
    assert d.logit.notna().all(), "calibration windows without a score"
    tr = d[d.split == "train"]
    oof = np.empty(len(tr))
    for i, j in GroupKFold(n_splits=5).split(tr, tr.label, tr.group_id):
        oof[j] = fit_modernbert(tr.iloc[i]).decision_function(tr.iloc[j][["logit"]].values)
    fusion = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(
        sigmoid(oof)[:, None], tr.label.values)
    mb = fit_modernbert(tr)
    fused = lambda x: sigmoid(fusion.decision_function(  # noqa: E731
        sigmoid(mb.decision_function(np.asarray(x)[:, None]))[:, None]))
    h = d[(d.split != "train") & d.english]
    pool = np.where(h.split == "calib", "academic:" + h.source, "unfamiliar")
    s = pd.Series(fused(h.logit.values)).groupby(pool)
    th = {t: max(threshold_at_fpr(g.values, t) for _, g in s) for t in TARGET_FPRS}
    return {"fused": fused, "thresholds": th}


def live_bench(part: str) -> dict[str, pd.DataFrame]:
    """Benchmark rows of one half with the live model's scores."""
    from .bench import academic as A

    sp = pd.read_parquet(SPLIT)
    sp = {b: set(g.text_sha1[g.part == part]) for b, g in sp.groupby("bench")}
    return {b: d[d.domain.isin(A.ACADEMIC[b]) & d.text_sha1.isin(sp[b])]
            for b, d in A.load_bench(LIVE_RUN).items()}


def text_scores(x: pd.DataFrame, fused) -> pd.Series:
    """Mean fused score over each text's windows; x has key "bench|sha|window" and logit."""
    k = x.key.str.split("|", expand=True)
    return pd.Series(fused(x.logit.values)).groupby([k[0].values, k[1].values]).mean()


def measures(B: dict, th: dict) -> dict:
    """The numbers the rule reads, plus the trade-off at an equal polished-human rate."""
    from .bench.metrics import auroc

    r, pol = {}, None
    d = B["detectrl"]
    pol = d[(d.label == 0) & (d.attack == "paraphrase_polish_human")].fused.values
    r["polished"] = float((pol >= th[0.01]).mean())
    for b, dm in SETS:
        x = B[b][B[b].domain == dm]
        h, a = x[(x.label == 0) & (x.attack == "none")].fused.values, x[x.label == 1].fused.values
        r[b] = {"auroc": auroc(np.r_[np.zeros(len(h)), np.ones(len(a))], np.r_[h, a]),
                "tpr1": float((a >= th[0.01]).mean()), "fpr1": float((h >= th[0.01]).mean()),
                "fpr5": float((h >= th[0.05]).mean()), "_ai": a}
    r["tpr"] = (r["raid_slice"]["tpr1"] + r["detectrl"]["tpr1"]) / 2
    r["_pol"] = pol
    return r


def equal_polish_tpr(r: dict, rate: float) -> float:
    """Mean TPR once the threshold flags no more than `rate` of polished human text."""
    from .train import threshold_at_fpr

    t = threshold_at_fpr(r["_pol"], rate + 1e-9)
    return float(np.mean([(r[b]["_ai"] >= t).mean() for b, _ in SETS]))


def eligible(r: dict, live: dict) -> bool:
    return r["polished"] <= POLISH_MAX and all(
        r[b]["fpr1"] <= max(0.01, live[b]["fpr1"]) and r[b]["fpr5"] <= max(0.05, live[b]["fpr5"])
        for b, _ in SETS)


def pick(res: dict) -> str | None:
    ok = [k for k, r in res.items() if k != "LIVE" and r["eligible"]]
    return max(ok, key=lambda k: res[k]["tpr"]) if ok else None


def choose(names: list[str], out: str) -> None:
    from .bench import academic as A

    live_cal = json.loads(A.cal_path(LIVE).read_text())
    B = live_bench("choose")
    res = {"LIVE": measures(B, A.thresholds(live_cal))}
    res["LIVE"]["thresholds"] = A.thresholds(live_cal)
    cal = cal_table()
    for n in names:
        c = calibrate(cal, pd.read_parquet(SCORES / n / "cal.parquet").set_index("key").logit)
        s = text_scores(pd.read_parquet(SCORES / n / "choose.parquet"), c["fused"])
        V = {}
        for b in ("raid_slice", "detectrl"):
            V[b] = B[b].assign(fused=B[b].text_sha1.map(s[b]))
            assert V[b].fused.notna().all(), f"{n}: unscored {b} texts"
        res[n] = measures(V, c["thresholds"]) | {"thresholds": c["thresholds"]}
    live = res["LIVE"]
    for r in res.values():
        r["tpr_equal_polish"] = equal_polish_tpr(r, live["polished"])
        r["eligible"] = eligible(r, live)
    best = pick(res)
    P = lambda v: f"{100 * v:.1f}"  # noqa: E731
    L = ["| variant | RAID AUROC | RAID TPR @1% | DetectRL AUROC | DetectRL TPR @1% | mean TPR | "
         "polished human flagged @1% | clean human @1% RAID / DetectRL | @5% | mean TPR at the live "
         "polished rate | eligible |", "|" + "---|" * 11]
    for k, r in res.items():
        a, d = r["raid_slice"], r["detectrl"]
        L.append(f"| {k} | {a['auroc']:.4f} | {P(a['tpr1'])} | {d['auroc']:.4f} | {P(d['tpr1'])} | "
                 f"{P(r['tpr'])} | {P(r['polished'])} | {P(a['fpr1'])} / {P(d['fpr1'])} | "
                 f"{P(a['fpr5'])} / {P(d['fpr5'])} | {P(r['tpr_equal_polish'])} | "
                 f"{'yes' if r['eligible'] else 'no'} |")
    print("\n".join(L))
    print(f"\nchosen: {best}")
    strip = lambda r: {k: (strip(v) if isinstance(v, dict) else v) for k, v in r.items()  # noqa: E731
                       if not str(k).startswith("_")}
    if out:
        with open(f"{out}.json", "w") as f:
            json.dump({"chosen": best, "variants": strip(res)}, f, indent=1)
        with open(f"{out}.md", "w") as f:
            f.write("# Choosing between variants (the choose half only)\n\nRules: docs section "
                    "13.1. All values in %, AUROC excepted.\n\n" + "\n".join(L)
                    + f"\n\nVariants scored: {len(names)}. Chosen: **{best}**.\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("choose")
    c.add_argument("names", nargs="+")
    c.add_argument("--out", default="")
    a = ap.parse_args()
    choose(a.names, a.out)
