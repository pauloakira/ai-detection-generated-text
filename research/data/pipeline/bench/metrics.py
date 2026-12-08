"""Benchmark metrics from per-text scores (no text needed).

Scores: `fused` and each detector alone (`p_lm_features_gpt2`, `p_modernbert`,
`p_classical_tfidf`), each the mean over a text's windows.

Thresholds
    bench   chosen on this benchmark's own clean human texts (attack == "none") at 1 % and 5 %
            FPR, as RAID's evaluation does (smallest threshold whose empirical FPR <= target).
            For RAID it is also done per domain (RAID's leaderboard protocol): `raid_protocol`.
            These are oracle thresholds: they show separability, not deployable accuracy.
    ours    the published calibration's operating points (fused only; the detectors alone have
            no published thresholds). This is what the app would flag.
Breakdowns (fused, both threshold kinds; AUROC for every score): generator, domain, attack,
length band (words in the normalised text), subset. AI rows in a group are compared with all
clean humans of the benchmark, except domain and length-band groups, which use the clean
humans of the same domain / band when there are at least MIN_HUMANS of them.
Leakage: every number is computed twice, on all texts and on texts with no exact or near
duplicate in our train / calib / calib_ood / calib_x windows (`independent`); the report leads with
`independent`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = ("fused", "p_lm_features_gpt2", "p_modernbert", "p_classical_tfidf", "p_heuristic_baseline")
FPRS = (0.01, 0.05)
LENGTH_BANDS = [(0, 100), (101, 200), (201, 300), (301, 400), (401, 10**9)]
MIN_HUMANS = 50
LEAK_SPLITS = ("train", "calib", "calib_ood", "calib_x")


def threshold_at_fpr(human: np.ndarray, fpr: float) -> float:
    """Smallest threshold t (score >= t flags AI) with empirical FPR <= fpr (= pipeline.train)."""
    s = np.sort(human)
    k = int(np.floor(fpr * len(s)))
    if k == 0:
        return float(np.nextafter(s[-1], np.inf))
    return float(np.nextafter(s[len(s) - k - 1], np.inf))


def auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def f1_best(y: np.ndarray, s: np.ndarray) -> float | None:
    from sklearn.metrics import precision_recall_curve

    ok = ~np.isnan(s)
    if len(np.unique(y[ok])) < 2:
        return None
    p, r, _ = precision_recall_curve(y[ok], s[ok])
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(f.max())


def _rate(s: np.ndarray, t: float) -> float | None:
    s = s[~np.isnan(s)]
    return None if len(s) == 0 else float((s >= t).mean())


def _band(n: pd.Series) -> pd.Series:
    lab = pd.Series("", index=n.index, dtype=object)
    for lo, hi in LENGTH_BANDS:
        lab[(n >= lo) & (n <= hi)] = f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}"
    return lab


def raid_protocol(d: pd.DataFrame, col: str, fpr: float) -> dict:
    """RAID evaluate.py: per-domain thresholds on clean humans; TPR over all AI rows."""
    hum = d[(d.label == 0) & (d.attack == "none")]
    ai = d[d.label == 1]
    thr = {dm: threshold_at_fpr(g[col].dropna().values, fpr)
           for dm, g in hum.groupby("domain") if g[col].notna().sum() > 0}
    t = ai.domain.map(thr)
    ok = t.notna() & ai[col].notna()
    return {"tpr": float((ai[col][ok] >= t[ok]).mean()) if ok.any() else None,
            "n_ai": int(ok.sum()), "thresholds": thr}


def _group_rows(d: pd.DataFrame, key: str, hum_all: pd.DataFrame, bench_thr: dict,
                ours: dict) -> list[dict]:
    rows = []
    for g, sub in d.groupby(key, dropna=False):
        ai = sub[sub.label == 1]
        hum_g = sub[(sub.label == 0) & (sub.attack == "none")]
        comp = hum_g if key in ("domain", "length_band") and len(hum_g) >= MIN_HUMANS else hum_all
        r = {key: g if g != "" else "(unknown)", "n_ai": int(len(ai)),
             "n_human": int((sub.label == 0).sum()), "human_comparator": int(len(comp))}
        for col in _present(d):
            y = np.r_[np.ones(len(ai)), np.zeros(len(comp))]
            r[f"auroc_{col}"] = auroc(y, np.r_[ai[col].values, comp[col].values]) if len(ai) else None
        for f in FPRS:
            r[f"tpr_bench@{f}"] = _rate(ai.fused.values, bench_thr[f]) if len(ai) else None
            r[f"tpr_ours@{f}"] = _rate(ai.fused.values, ours[f]) if len(ai) else None
            hs = sub[sub.label == 0].fused.values
            r[f"fpr_ours@{f}"] = _rate(hs, ours[f]) if len(hs) else None
        rows.append(r)
    return rows


def summarise(d: pd.DataFrame, ours: dict[float, float]) -> dict:
    """d: one bench's labelled per-text scores (label in {0, 1})."""
    d = d[d.label.isin([0, 1]) & d.fused.notna()].copy()
    d["length_band"] = _band(d.n_words)
    hum = d[(d.label == 0) & (d.attack == "none")]
    hum_att = d[(d.label == 0) & (d.attack != "none")]
    ai = d[d.label == 1]
    out = {"n_texts": int(len(d)), "n_ai": int(len(ai)), "n_human_clean": int(len(hum)),
           "n_human_attacked": int(len(hum_att)), "detectors": {}}
    if len(hum) == 0 or len(ai) == 0:
        out["note"] = "needs both clean human and AI texts"
        return out
    bench_thr = {}
    for col in _present(d):
        r = {"auroc": auroc(d.label.values, d[col].values),
             "auroc_clean": auroc(np.r_[np.ones(len(ai)), np.zeros(len(hum))],
                                  np.r_[ai[col].values, hum[col].values]),
             "f1_best": f1_best(d.label.values, d[col].values)}
        for f in FPRS:
            t = threshold_at_fpr(hum[col].dropna().values, f)
            if col == "fused":
                bench_thr[f] = t
            r[f"bench@{f}"] = {"threshold": t, "tpr": _rate(ai[col].values, t),
                               "fpr_attacked_humans": _rate(hum_att[col].values, t)}
            if d.bench.iloc[0].startswith("raid"):
                rp = raid_protocol(d, col, f)
                r[f"raid_protocol@{f}"] = {"tpr": rp["tpr"], "n_ai": rp["n_ai"]}
        out["detectors"][col] = r
    out["ours"] = {}
    for f in FPRS:
        t = ours[f]
        out["ours"][f] = {"threshold": t, "tpr": _rate(ai.fused.values, t),
                          "fpr_clean_humans": _rate(hum.fused.values, t),
                          "fpr_attacked_humans": _rate(hum_att.fused.values, t),
                          "f1": _f1(d.label.values, d.fused.values >= t)}
    out["by"] = {k: _group_rows(d, k, hum, bench_thr, ours)
                 for k in ("generator", "domain", "attack", "length_band", "subset")}
    return out


def _present(d: pd.DataFrame) -> list[str]:
    """Score columns this run has (a ModernBERT-only re-score has no GPT-2 / TF-IDF scores)."""
    return [c for c in SCORES if c in d and d[c].notna().any()]


def _f1(y: np.ndarray, flag: np.ndarray) -> float:
    tp = float((flag & (y == 1)).sum())
    fp = float((flag & (y == 0)).sum())
    fn = float((~flag & (y == 1)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def leak_counts(d: pd.DataFrame) -> dict:
    if "leak_near" not in d:
        return {"checked": False}
    return {"checked": True, "n": int(len(d)),
            "exact": int(d.leak_exact.sum()), "near_or_exact": int(d.leak_near.sum()),
            "by_split": d[d.leak_near].leak_split.value_counts().to_dict(),
            "excluded_from_independent": int(d.leak_split.isin(LEAK_SPLITS).sum())}


def evaluate(scores: dict[str, pd.DataFrame], ours: dict[float, float],
             independence: dict[str, dict]) -> dict:
    res = {"thresholds_ours": ours, "benches": {}}
    for bench, d in scores.items():
        r = {"n_rows": int(len(d)), "n_unscored": int(d.fused.isna().sum()),
             "leak": leak_counts(d), "independence": independence.get(bench, {})}
        if (d.label >= 0).any():
            r["all"] = summarise(d, ours)
            if "leak_split" in d:
                r["independent"] = summarise(d[~d.leak_split.isin(LEAK_SPLITS)], ours)
        else:
            s = d.fused.dropna()
            r["unlabelled"] = {"n_scored": int(len(s)),
                               "share_flagged_ours": {f: float((s >= t).mean()) for f, t in ours.items()},
                               "band_counts": d.band.value_counts().to_dict()}
        res["benches"][bench] = r
    return res


def _p(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def _a(x):
    return "–" if x is None else f"{x:.3f}"


def markdown(res: dict, meta: dict) -> str:
    L = [f"# Benchmark results: calibration {meta.get('calibration')}\n",
         f"Run `{meta.get('run_id')}` ({meta.get('mode')}), {meta.get('created')}. "
         "Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds "
         "chosen on each benchmark's own clean human texts; `ours` are the published operating "
         "points (1 % = likely AI, 5 % = uncertain).\n"]
    for bench, r in res["benches"].items():
        L.append(f"\n## {bench}\n")
        ind = r.get("independence") or {}
        if ind:
            L.append("**Independence:** " + "; ".join(f"{k}: {v}" for k, v in ind.items()) + "\n")
        lk = r["leak"]
        if lk.get("checked"):
            L.append(f"**Overlap with our windows:** {lk['exact']} exact, {lk['near_or_exact']} "
                     f"exact-or-near of {lk['n']} texts; by split {lk['by_split']}; "
                     f"{lk['excluded_from_independent']} excluded from `independent`.\n")
        else:
            L.append("**Overlap with our windows:** not checked (no leak index).\n")
        if "unlabelled" in r:
            u = r["unlabelled"]
            L.append(f"Labels hidden: {u['n_scored']} texts scored. Share flagged at our 1 % / 5 % "
                     f"thresholds: {_p(u['share_flagged_ours'][0.01])} / "
                     f"{_p(u['share_flagged_ours'][0.05])}. Use `raid-predictions` for the "
                     "leaderboard file (not submitted).\n")
            continue
        for view in ("independent", "all"):
            s = r.get(view)
            if not s or "detectors" not in s or not s["detectors"]:
                continue
            L.append(f"\n### {view} ({s['n_ai']} AI, {s['n_human_clean']} clean human, "
                     f"{s['n_human_attacked']} attacked human)\n")
            L.append("| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | "
                     "RAID protocol 1% / 5% |")
            L.append("|---|---|---|---|---|---|")
            for col, m in s["detectors"].items():
                rp = (f"{_p(m['raid_protocol@0.01']['tpr'])} / {_p(m['raid_protocol@0.05']['tpr'])}"
                      if "raid_protocol@0.01" in m else "–")
                L.append(f"| {col} | {_a(m['auroc'])} | {_a(m['f1_best'])} | "
                         f"{_p(m['bench@0.01']['tpr'])} | {_p(m['bench@0.05']['tpr'])} | {rp} |")
            o = s["ours"]
            L.append(f"\nFused at **our** thresholds: 1 % → TPR {_p(o[0.01]['tpr'])}, human FPR "
                     f"{_p(o[0.01]['fpr_clean_humans'])} (attacked humans "
                     f"{_p(o[0.01]['fpr_attacked_humans'])}); 5 % → TPR {_p(o[0.05]['tpr'])}, "
                     f"human FPR {_p(o[0.05]['fpr_clean_humans'])} (attacked "
                     f"{_p(o[0.05]['fpr_attacked_humans'])}), F1 {_a(o[0.05]['f1'])}.\n")
            if view != "independent" and "independent" in r:
                continue
            for key, rows in s["by"].items():
                L.append(f"\n#### by {key}\n")
                L.append(f"| {key} | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | "
                         "TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |")
                L.append("|---|---|---|---|---|---|---|")
                for x in rows:
                    L.append(f"| {x[key]} | {x['n_ai']} / {x['n_human']} | {_a(x['auroc_fused'])} | "
                             f"{_a(x.get('auroc_p_lm_features_gpt2'))} / {_a(x.get('auroc_p_modernbert'))} / "
                             f"{_a(x.get('auroc_p_classical_tfidf'))} | {_p(x['tpr_bench@0.01'])} / "
                             f"{_p(x['tpr_bench@0.05'])} | {_p(x['tpr_ours@0.01'])} / "
                             f"{_p(x['tpr_ours@0.05'])} | {_p(x['fpr_ours@0.01'])} / "
                             f"{_p(x['fpr_ours@0.05'])} |")
    return "\n".join(L) + "\n"


def raid_predictions(scores: pd.DataFrame, out: Path, col: str = "fused") -> dict:
    """RAID leaderboard format: [{"id": ..., "score": ...}] for every test id (raid.detect).
    Unscorable texts get 0.0 and are counted. Writes the file only; never submits."""
    d = scores[scores.bench == "raid_test"]
    s = d[col].astype(float)
    n_missing = int(s.isna().sum())
    recs = [{"id": i, "score": float(v)} for i, v in zip(d.text_id, s.fillna(0.0))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(recs))
    return {"n": len(recs), "n_unscored_as_zero": n_missing, "path": str(out), "score": col}
