"""Glued sentences: did the detectors learn "no space after a full stop" means human? (docs 15.3)

    python -m pipeline.glue_check build      # free: repaired texts -> <SSD>/datasets/glue/fix.parquet
    RB_PREP_TIMEOUT_MIN=8 modal run -m pipeline.robust_modal --mode prepare-fix --max-usd 0.04
    modal run -m pipeline.robust_modal --mode score --no-with-cal \
        --part calfix,calpfix,devfix,choosefix,calglue --specs "A=1.0*A;P14=1.0*P14;PA65=..."
    python -m pipeline.glue_check report     # free

The repair inserts one space where a sentence ends and the next begins with no space between
("species.Another" -> "species. Another"). Nothing else in the text changes. The placebo does the
opposite on human calibration windows that have no glue: it removes the space at one sentence
boundary. Only texts the repair changes are scored again; every other score is reused.
Only choosing halves and the choosing part of DetectRL's arXiv texts are read.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from .paths import DATASETS, SSD

GLUE = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z])")
SPACED = re.compile(r"(?<=[a-z]{2}[.!?]) (?=[A-Z][a-z])")
OUT = DATASETS / "glue"
SEED = 16
N_PLACEBO = 1000
MODELS = {"A": "1.0*A", "P14": "1.0*P14", "PA65": "0.65*P14+0.35*A"}
# section 15.3, fixed before any score was read
FLAG_RISE, FPR_LIMIT = 0.01, 0.015


def repair(t: str) -> str:
    return GLUE.sub(" ", t)


def add_glue(t: str, rng: np.random.Generator) -> str:
    m = list(SPACED.finditer(t))
    if not m:
        return t
    i = m[rng.integers(len(m))].start()
    return t[:i] + t[i + 1:]


def has_glue(t: str) -> bool:
    return GLUE.search(t) is not None


# ------------------------------------------------------------------------------ build
def _cal() -> pd.DataFrame:
    from .paths import WINDOWS
    from .robust import cal_table

    c = cal_table()
    w = pd.read_parquet(WINDOWS / "windows_reduced.parquet", columns=["win_id", "text"])
    return c.merge(w, on="win_id", how="left")


def _dev_texts() -> pd.DataFrame:
    from .bench.data import load
    from .stage1 import part_of, texts_of

    seen = set(load("detectrl", SSD / "bench_cache").text_sha1)
    m = json.loads((SSD / "bench_cache" / "detectrl_master" / "arxiv_2800.json").read_text())
    d = texts_of(m, seen)
    d = d[d.id.map(part_of) == "dev"]
    scored = pd.read_parquet(SSD / "bench" / "robust" / "A" / "dev.parquet").key
    keep = set(scored.str.rsplit("|", n=1).str[0])
    d = d.assign(tkey=d.kind + "|" + d.id.astype(str) + "|" + d.llm)
    return d[d.tkey.isin(keep)].reset_index(drop=True)


def _choose_texts() -> pd.DataFrame:
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from .bench.data import load

    sp = pd.read_parquet(SSD / "bench" / "robust_split.parquet")
    out = []
    for b in ("raid_slice", "detectrl"):
        keep = set(sp.text_sha1[(sp.bench == b) & (sp.part == "choose")])
        d = load(b, SSD / "bench_cache")
        d = d[d.text_sha1.isin(keep)].drop_duplicates("text_sha1")
        out.append(pd.DataFrame({"tkey": b + "|" + d.text_sha1, "text": d.text.values}))
    return pd.concat(out, ignore_index=True)


def _windows(d: pd.DataFrame, part: str) -> pd.DataFrame:
    from .bench.score import split_windows

    d = d.reset_index(drop=True)
    w = split_windows(d.text)
    j = w.groupby("tix").cumcount()
    return pd.DataFrame({"key": d.tkey.values[w.tix.values] + "|" + j.astype(str).values,
                         "part": part, "text": w.text.values})


def build() -> None:
    from .textnorm import normalise

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    c = _cal()
    fixed = c.text.map(repair)
    ch = fixed != c.text
    rows = [pd.DataFrame({"key": c.win_id[ch], "part": "calfix", "text": fixed[ch]})]
    clean = c[(c.label == 0) & ~c.text.map(has_glue) & c.text.str.contains(SPACED)]
    pl = clean.sample(min(N_PLACEBO, len(clean)), random_state=SEED)
    rows.append(pd.DataFrame({"key": pl.win_id, "part": "calglue",
                              "text": [add_glue(t, rng) for t in pl.text]}))
    p = pd.read_parquet(DATASETS / "step2" / "extra_windows.parquet")
    p = p[p.part == "calp"]
    pf = p.text.map(repair)
    rows.append(pd.DataFrame({"key": p.win_id[pf != p.text], "part": "calpfix",
                              "text": pf[pf != p.text]}))
    info = {"cal windows": len(c), "cal changed": int(ch.sum()), "placebo": len(pl),
            "calp changed": int((pf != p.text).sum())}
    for name, d, part in (("dev", _dev_texts(), "devfix"), ("choose", _choose_texts(), "choosefix")):
        n = d.text.map(normalise)
        f = n.map(repair)
        d = d.assign(text=f)[f != n]
        info[f"{name} texts"], info[f"{name} changed"] = len(n), len(d)
        rows.append(_windows(d, part))
    t = pd.concat(rows, ignore_index=True)
    assert t.key.is_unique
    info["windows to score"] = len(t)
    t.to_parquet(OUT / "fix.parquet", index=False)
    (OUT / "build.json").write_text(json.dumps(info, indent=1))
    print(info)


# ------------------------------------------------------------------------------ report
def _swap(before: pd.DataFrame, after: pd.DataFrame, level: int) -> pd.DataFrame:
    """Replace every window of a changed item (key prefix of `level` parts) by its new windows."""
    if after.empty:
        return before
    pre = lambda k: k.str.split("|").str[:level].str.join("|")  # noqa: E731
    gone = set(pre(after.key))
    return pd.concat([before[~pre(before.key).isin(gone)], after], ignore_index=True)


def _ci(x: np.ndarray, groups: np.ndarray, rng, n=1000) -> list[float]:
    ids, code = np.unique(groups, return_inverse=True)
    m = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[code]
        m.append(np.average(x, weights=w) if w.sum() else np.nan)
    return np.nanquantile(m, [.025, .975]).tolist()


def model_views(n: str) -> dict:
    from .robust import SCORES

    rd = lambda p: pd.read_parquet(SCORES / n / f"{p}.parquet")  # noqa: E731
    fx = lambda p: pd.read_parquet(SCORES / n / f"{p}fix.parquet")  # noqa: E731
    v = {"before": {p: rd(p) for p in ("cal", "calp", "dev", "choose")}}
    v["after"] = {"cal": _swap(v["before"]["cal"], fx("cal"), 1),
                  "calp": _swap(v["before"]["calp"], fx("calp"), 1),
                  "dev": _swap(v["before"]["dev"], fx("dev"), 3),
                  "choose": _swap(v["before"]["choose"], fx("choose"), 2)}
    v["placebo"] = rd("calglue")
    return v


def evaluate(n: str, cal: pd.DataFrame, B: dict, rng) -> dict:
    from .robust import calibrate, measures, text_scores
    from .stage1 import EDITED, HUMAN
    from .step2 import POLISHED_CAL_MAX
    from .train import threshold_at_fpr

    V = model_views(n)
    R = {}
    for view in ("before", "after"):
        s = V[view]
        c = calibrate(cal, s["cal"].set_index("key").logit)
        th = dict(c["thresholds"])
        if n != "A":            # the live model keeps its own rule, as in section 14.9
            cp = c["fused"](s["calp"].logit.values)
            th[0.01] = max(th[0.01], threshold_at_fpr(cp, POLISHED_CAL_MAX))
            th[0.05] = min(th[0.05], th[0.01])
        f = c["fused"]
        x = s["dev"]
        dv = pd.Series(f(x.logit.values)).groupby(x.key.str.rsplit("|", n=1).str[0].values).mean()
        kind = dv.index.str.split("|").str[0]
        k1 = pd.Series(dv.values >= th[0.01]).groupby(kind).mean()
        ts = text_scores(s["choose"], f)
        BB = {b: B[b].assign(fused=B[b].text_sha1.map(ts[b])) for b in ("raid_slice", "detectrl")}
        assert all(v.fused.notna().all() for v in BB.values())
        m = measures(BB, th)
        hum = {"choosing": dv[kind == "abstract"].values,
               "choosing polished": dv[kind == HUMAN].values}
        for b, dm in (("raid_slice", "abstracts"), ("detectrl", "arxiv")):
            x = BB[b][(BB[b].domain == dm) & (BB[b].label == 0) & (BB[b].attack == "none")]
            hum[b] = x.fused.values
        cl = cal.assign(logit=cal.win_id.map(s["cal"].set_index("key").logit))
        thr_h = cl[(cl.split != "train") & cl.english & (cl.label == 0)]
        R[view] = {
            "thresholds": {str(k): float(v) for k, v in th.items()},
            "f": f, "th": th,
            "choosing": {"human@1": float(k1["abstract"]), "polished_human@1": float(k1[HUMAN]),
                         "unedited_ai@1": float(k1["direct_prompt"]),
                         "polished_ai@1": float(k1["paraphrase_polish_llm"]),
                         "edited_ai@1": float(k1[EDITED].mean())},
            "raid": {k: v for k, v in m["raid_slice"].items() if k[0] != "_"},
            "detectrl": {k: v for k, v in m["detectrl"].items() if k[0] != "_"},
            "detectrl_polished_human@1": m["polished"],
            "cal_threshold_humans@1": float((f(thr_h.logit.values) >= th[0.01]).mean()),
            "human_quantiles": {k: np.quantile(v, [.1, .5, .9, .99]).tolist()
                                for k, v in hum.items()}}
    # paired: the same windows before and after (old thresholds and score map)
    f, th = R["before"]["f"], R["before"]["th"]
    b = V["before"]["cal"].set_index("key").logit
    a = V["after"]["cal"].set_index("key").logit
    out = {}
    for lab, name in ((0, "human"), (1, "ai")):
        g = cal[(cal.label == lab) & cal.win_id.isin(V["after"]["cal"].key) &
                cal.text.map(has_glue)]
        lb, la = b.reindex(g.win_id).values, a.reindex(g.win_id).values
        d = la - lb
        out[f"glued_{name}"] = {
            "n": len(g), "mean_logit_change": float(d.mean()),
            "ci": _ci(d, g.group_id.values, rng), "share_up": float((d > 0).mean()),
            "flag@1_before": float((f(lb) >= th[0.01]).mean()),
            "flag@1_after": float((f(la) >= th[0.01]).mean()),
            "by_source": {s: {"n": int((g.source == s).sum()),
                              "mean_logit_change": float(d[(g.source == s).values].mean())}
                          for s in sorted(g.source.unique())}}
    pl = V["placebo"].set_index("key").logit
    g = cal[cal.win_id.isin(pl.index)]
    d = pl.reindex(g.win_id).values - b.reindex(g.win_id).values
    out["placebo_human"] = {"n": len(g), "mean_logit_change": float(d.mean()),
                            "ci": _ci(d, g.group_id.values, rng),
                            "share_down": float((d < 0).mean()),
                            "flag@1_before": float((f(b.reindex(g.win_id).values) >= th[0.01]).mean()),
                            "flag@1_after": float((f(pl.reindex(g.win_id).values) >= th[0.01]).mean())}
    # human windows that set the thresholds, old map and thresholds, text before and after
    h = cal[(cal.split != "train") & cal.english & (cal.label == 0)]
    out["threshold_humans_old_rule"] = {
        "n": len(h), "glued_share": float(h.text.map(has_glue).mean()),
        "flag@1_before": float((f(b.reindex(h.win_id).values) >= th[0.01]).mean()),
        "flag@1_after": float((f(a.reindex(h.win_id).values) >= th[0.01]).mean())}
    for v in ("before", "after"):
        R[v].pop("f"), R[v].pop("th")
    R["paired"] = out
    return R


def verdict(R: dict) -> dict:
    p = R["paired"]
    up = p["glued_human"]["ci"][0] > 0
    down = p["placebo_human"]["ci"][1] < 0
    learned = "yes" if up and down else ("no" if not up and not down else "mixed")
    rise = p["glued_human"]["flag@1_after"] - p["glued_human"]["flag@1_before"]
    fpr = p["threshold_humans_old_rule"]["flag@1_after"]
    return {"learned": learned, "flag_rise_glued": rise, "threshold_humans_after": fpr,
            "matters": bool(rise >= FLAG_RISE or fpr > FPR_LIMIT)}


def report(out: str) -> None:
    from .robust import cal_table, live_bench

    cal = _cal()
    assert len(cal) == len(cal_table())
    B = live_bench("choose")
    rng = np.random.default_rng(SEED)
    R = {n: evaluate(n, cal, B, rng) for n in MODELS}
    for n in R:
        R[n]["verdict"] = verdict(R[n])
    pc = lambda x: f"{100 * x:.1f}"  # noqa: E731
    L = ["# Glued sentences: repaired and scored again (docs section 15.3)", "",
         "Repair: one space where a sentence runs into the next ('species.Another'). Choosing "
         "halves only. % at each model's 1 % point.", "", "## Verdict", ""]
    for n, r in R.items():
        v = r["verdict"]
        L.append(f"- **{n}: learned \"glued = human\": {v['learned']}; matters for false alarms: "
                 f"{'yes' if v['matters'] else 'no'}** (glued human windows flagged "
                 f"{pc(r['paired']['glued_human']['flag@1_before'])} → "
                 f"{pc(r['paired']['glued_human']['flag@1_after'])} %; threshold-setting humans "
                 f"after repair {pc(v['threshold_humans_after'])} %)")
    L += ["", "## The same windows before and after (old score map and thresholds)", "",
          "| model | windows | n | mean logit change | 95 % interval | share moved | flagged before % "
          "| flagged after % |", "|---|---|---|---|---|---|---|---|"]
    for n, r in R.items():
        for k, lab in (("glued_human", "human, glue repaired"), ("glued_ai", "AI, glue repaired"),
                       ("placebo_human", "human, glue added (placebo)")):
            x = r["paired"][k]
            mv = x.get("share_up", x.get("share_down"))
            L.append(f"| {n} | {lab} | {x['n']} | {x['mean_logit_change']:+.3f} | "
                     f"{x['ci'][0]:+.3f} to {x['ci'][1]:+.3f} | {pc(mv)} | "
                     f"{pc(x['flag@1_before'])} | {pc(x['flag@1_after'])} |")
    L += ["", "By source, human, glue repaired (mean logit change): " + "; ".join(
        f"{n} " + ", ".join(f"{s} {x['mean_logit_change']:+.3f} (n {x['n']})"
                            for s, x in r["paired"]["glued_human"]["by_source"].items())
        for n, r in R.items()), ""]
    L += ["## Every set, before and after (thresholds refit on the repaired calibration text)", "",
          "| | " + " | ".join(f"{n} before | {n} after" for n in R) + " |",
          "|" + "---|" * (1 + 2 * len(R))]
    rows = [("thresholds: 1 % point", lambda r: f"{r['thresholds']['0.01']:.4f}"),
            ("thresholds: 5 % point", lambda r: f"{r['thresholds']['0.05']:.4f}"),
            ("threshold-setting humans flagged", lambda r: pc(r["cal_threshold_humans@1"])),
            ("choosing: human abstracts flagged", lambda r: pc(r["choosing"]["human@1"])),
            ("choosing: polished human flagged", lambda r: pc(r["choosing"]["polished_human@1"])),
            ("choosing: unedited AI caught", lambda r: pc(r["choosing"]["unedited_ai@1"])),
            ("choosing: polished AI caught", lambda r: pc(r["choosing"]["polished_ai@1"])),
            ("choosing: edited AI caught (mean of six)", lambda r: pc(r["choosing"]["edited_ai@1"])),
            ("RAID abstracts: AI caught", lambda r: pc(r["raid"]["tpr1"])),
            ("RAID abstracts: humans flagged, 1 % / 5 % point",
             lambda r: f"{pc(r['raid']['fpr1'])} / {pc(r['raid']['fpr5'])}"),
            ("RAID abstracts: AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
            ("DetectRL arXiv: AI caught", lambda r: pc(r["detectrl"]["tpr1"])),
            ("DetectRL arXiv: humans flagged, 1 % / 5 % point",
             lambda r: f"{pc(r['detectrl']['fpr1'])} / {pc(r['detectrl']['fpr5'])}"),
            ("DetectRL arXiv: polished humans flagged", lambda r: pc(r["detectrl_polished_human@1"])),
            ("DetectRL arXiv: AUROC", lambda r: f"{r['detectrl']['auroc']:.4f}")]
    for lab, fn in rows:
        L.append(f"| {lab} | " + " | ".join(f"{fn(R[n]['before'])} | {fn(R[n]['after'])}"
                                            for n in R) + " |")
    L += ["", "## Human score distributions (fused score; 10th, 50th, 90th, 99th percentile)", "",
          "| model | set | before | after |", "|---|---|---|---|"]
    for n, r in R.items():
        for k in r["before"]["human_quantiles"]:
            q = lambda v: " / ".join(f"{x:.3f}" for x in v)  # noqa: E731
            L.append(f"| {n} | {k} | {q(r['before']['human_quantiles'][k])} | "
                     f"{q(r['after']['human_quantiles'][k])} |")
    t = R["A"]["paired"]["threshold_humans_old_rule"]
    L += ["", f"Threshold-setting human windows (live model's calibration set): {t['n']}, of which "
          f"{pc(t['glued_share'])} % contain glue.", ""]
    text = "\n".join(L)
    print(text)
    with open(f"{out}.md", "w") as f:
        f.write(text)
    with open(f"{out}.json", "w") as f:
        json.dump(R, f, indent=1, default=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "report"])
    ap.add_argument("--out", default="reports/glue_check")
    a = ap.parse_args()
    build() if a.step == "build" else report(a.out)


if __name__ == "__main__":
    main()
