"""Choose between weight mixes and training variants (docs section 13.1). Light: saved scores only.

    python -m pipeline.robust choose NAME [NAME ...] [--out reports/robust_choose]

    python -m pipeline.robust verdict NAME --out reports/robust_vs_2026.12.4

Calibrates each variant as 2026.12.4 was (same rows, same thresholds rule, via pipeline.train's own
functions), reads its scores on the "choose" half of the benchmarks and applies the fixed rule.
`LIVE` (the saved scores and published thresholds of 2026.12.4) is always the first row.

verdict compares one variant with the live model on the "final" half (section 13.1's three rules),
then on both halves, MAGE and our own held-out windows, for what got better and worse.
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


def rule(r: dict, polished_all: float, pair: dict) -> dict:
    """Section 13.1's verdict. r: {"LIVE": measures, "NEW": measures} on the final half."""
    o, n = r["LIVE"], r["NEW"]
    better = [f"{b} {k}" for b, p in pair.items() for k in p if p[k]["verdict"] == "better"]
    lower = [f"{b} {k}" for b, _ in SETS for k in ("auroc", "tpr1") if n[b][k] < o[b][k]]
    v = {"1 no lower": not lower, "1 one better": bool(better),
         "2 polished": n["polished"] <= POLISH_MAX and polished_all <= POLISH_MAX,
         "3 clean": all(n[b]["fpr1"] <= 0.01 and n[b]["fpr5"] <= 0.05 for b, _ in SETS)}
    return {"lower": lower, "better": better, "checks": v, "pass": all(v.values())}


def verdict(name: str, out: str) -> None:
    from .bench import academic as A
    from .bench.compare_reduced import MIN_AUROC, MIN_TPR, markdown, paired
    from .bench.compare_reduced import verdict as call
    from .exclude import excluded
    from .paths import CALIBRATION

    d = SCORES / name
    cal_lg = pd.read_parquet(d / "cal.parquet").set_index("key").logit
    c = calibrate(cal_table(), cal_lg)
    th = {"LIVE": A.thresholds(json.loads(A.cal_path(LIVE).read_text())), "NEW": c["thresholds"]}
    fin = pd.read_parquet(d / "final.parquet")
    bx = fin.key.str.count(r"\|") == 2
    s = text_scores(pd.concat([fin[bx], pd.read_parquet(d / "choose.parquet")]), c["fused"])
    half = {"final": live_bench("final"), "choose": live_bench("choose")}
    half["both"] = {b: pd.concat([half["final"][b], half["choose"][b]]) for b in half["final"]}

    def new(B):
        V = {b: x.assign(fused=x.text_sha1.map(s[b])) for b, x in B.items()}
        assert all(x.fused.notna().all() for x in V.values())
        return V

    res = {"models": {"LIVE": [LIVE, LIVE_RUN], "NEW": [name, "robust"]},
           "thresholds": {k: {str(f): t for f, t in v.items()} for k, v in th.items()}}
    F, V = half["final"], new(half["final"])
    m = {"LIVE": measures(F, th["LIVE"]), "NEW": measures(V, th["NEW"])}
    pol_all = measures(new(half["both"]), th["NEW"])["polished"]
    pair = {}
    for b, dm in SETS:
        x, y = (q[b][(q[b].label == 1) | (q[b].attack == "none")] for q in (F, V))
        p = paired(x, y, th["LIVE"][0.01], th["NEW"][0.01])
        p["auroc"]["verdict"] = call(p["auroc"], MIN_AUROC)
        p["tpr@0.01"]["verdict"] = call(p["tpr@0.01"], MIN_TPR)
        pair[b] = p
    res["rule"] = rule(m, pol_all, pair) | {
        "polished_final": {k: v["polished"] for k, v in m.items()}, "polished_both_new": pol_all,
        "equal_polish_tpr": {k: equal_polish_tpr(v, m["LIVE"]["polished"]) for k, v in m.items()}}
    res["paired"] = {f"{b}:{dm} (final half)": {"NEW": pair[b]} for b, dm in SETS}
    # our own windows: the live model's saved scores against the variant's
    sc = pd.read_parquet(CALIBRATION / LIVE / "scores.parquet")
    sc = sc[sc.english.astype(bool) & ~sc.win_id.isin(excluded("own_human"))]
    lg = pd.concat([cal_lg, fin[~bx].set_index("key").logit])
    nw = sc[sc.win_id.isin(lg.index)]
    nw = nw.assign(fused=c["fused"](nw.win_id.map(lg).values))
    own = {"LIVE": sc[sc.win_id.isin(nw.win_id)], "NEW": nw}
    res["ours"] = {k: A.ours_rows(x, th[k]) for k, x in own.items()}
    res["nonacademic"] = {k: A.ours_nonacademic(x[x.split != "calib_x"], th[k])
                          for k, x in own.items()}
    L = [f"# {name} against {LIVE}", "", f"Rules: docs section 13.1. Verdict on the final half: "
         f"**{'pass' if res['rule']['pass'] else 'fail'}**.", "", "```",
         json.dumps(res["rule"], indent=1), "```", ""]
    for h in ("final", "both"):
        B = {"LIVE": half[h], "NEW": new(half[h])}
        res["bench"] = {k: A.bench_rows(x, th[k]) for k, x in B.items()}
        res[f"bench_{h}"] = res["bench"]
        t = markdown(res).split("\n")
        # the table builder's own title and introduction belong to the large-model report
        body = t[t.index("## Differences from the first model (paired, 95 % interval)"):]
        if h == "both":
            body = body[body.index("## Benchmarks"):]
            body = body[:body.index("## Our held-out academic text")]
        L += [f"# {'Final half' if h == 'final' else 'Both halves (the choose half was used to pick)'}",
              ""] + body
    res.pop("bench")
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    with open(f"{out}.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["rule"], indent=1))
    print(f"report -> {out}.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("choose")
    c.add_argument("names", nargs="+")
    c.add_argument("--out", default="")
    v = sub.add_parser("verdict")
    v.add_argument("name")
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    choose(a.names, a.out) if a.cmd == "choose" else verdict(a.name, a.out)
