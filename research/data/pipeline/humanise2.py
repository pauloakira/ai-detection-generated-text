"""Humanised AI text, three fresh seeds of the stage 1 recipe (docs sections 17.23 and 17.24).

    python -m pipeline.humanise2 raid-wide            # free: widened RAID humans of the choose half
    python -m pipeline.humanise2 fix                  # free: windows to score -> humanise2/fix.parquet
    python -m pipeline.humanise2 runs                 # prints the --runs JSON for the training call
    (Modal: train H16-H18; prepare and score; docs 17.24)
    python -m pipeline.humanise2 verify --name H16 --dir <staging>/models/H16   # free, Mac CPU
    python -m pipeline.humanise2 report               # free: the rule of 17.23.2

No Poe call is made in this round. The data is stage 1's fc4h, unchanged.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json

import numpy as np
import pandas as pd

from . import humanise1 as H1
from .paths import DATASETS, SSD

OUT = DATASETS / "humanise2"
SEEDS = (16, 17, 18)
OLD = (14, 15)
RECIPE = dict(H1.RECIPE)          # identical to stage 1; only the last checkpoint is a candidate
SEED = 82

RAID_GLOB = str(SSD / "hf_cache" / "hub" / "datasets--liamdugan--raid" / "snapshots" / "*" /
                "raid" / "partial-train" / "0000.parquet")
LEAK_INDEXES = ("leak_index_2026.12.3.npz", "leak_index_2026.12.5.npz")
RW = ("rwv1", "rwv2")

# rule part 2: no single seed may miss a check by more than these (docs 17.23.2)
WORST = {"polished_max": 0.07, "edited_gain": 0.03, "unedited_drop": 0.05, "auroc_drop": 0.008,
         "tpr_drop": 0.05, "fpr1": (0.02, 0.01), "fpr5": (0.07, 0.02), "polished_ai_drop": 0.06,
         "humanised_gain": 0.05, "humanised_human_max": 0.07}

VERIFY_N, VERIFY_MEDIAN, VERIFY_MAX = 12, 0.01, 0.05
RAID_CLEAN_N = 224                 # check 4's RAID humans: stage 1's clean texts (docs 17.24, choice ii)


def names(seeds=SEEDS) -> list[str]:
    return [f"H{s}" for s in seeds]


# ------------------------------------------------------------------------------ widened RAID humans
def _u(key: str) -> float:
    from .bench.holdout import _u as u

    return u(key)


def raid_wide() -> None:
    """RAID abstracts humans never trained on (test base split), choose half by section 13's hash,
    minus pretraining-overlap sources and leaks. Clean and attacked rows (docs 17.23.3). Reported
    outside the rule only (docs 17.24, choice ii)."""
    import pyarrow.parquet as pq

    from .bench.data import _base_split
    from .bench.leak import LeakIndex
    from .bench.metrics import LEAK_SPLITS
    from .bench.score import split_windows
    from .exclude import excluded

    (f,) = glob.glob(RAID_GLOB)
    t = pq.read_table(f, columns=["id", "source_id", "model", "attack", "domain", "generation"]
                      ).to_pandas()
    h = t[(t.model == "human") & (t.domain == "abstracts")].copy()
    h = h[[_base_split(f"raid:{g}") == "test" for g in h.source_id]]
    h["text"] = h.generation.fillna("").astype(str)
    h["attack"] = h.attack.fillna("none")
    h["text_sha1"] = [hashlib.sha1(x.encode()).hexdigest()[:16] for x in h.text]
    info = {"test_split_rows": len(h), "test_split_sources": int(h.source_id.nunique())}
    # the part of each source: the existing split where the source has texts in it, else the hash
    sp = pd.read_parquet(SSD / "bench" / "robust_split.parquet")
    sp = sp[sp.bench == "raid_slice"].set_index("text_sha1").part
    known = h.assign(part=h.text_sha1.map(sp)).dropna(subset=["part"])
    by_src = known.groupby("source_id").part.agg(set)
    assert (by_src.map(len) == 1).all(), "a source straddles the parts"
    hashed = {s: "choose" if _u(f"raid:{s}") < 0.5 else "final" for s in h.source_id.unique()}
    disagree = [s for s, p in by_src.items() if next(iter(p)) != hashed[s]]
    assert not disagree, f"{len(disagree)} sources disagree with the hash"
    h["part"] = h.source_id.map(hashed)
    h = h[h.part == "choose"].drop_duplicates("text_sha1")
    info["choose_rows"], info["choose_sources"] = len(h), int(h.source_id.nunique())
    info["already_in_slice"] = int(h.text_sha1.isin(sp.index).sum())
    # pretraining overlap: drop a source whose text is on the list (its attacked texts are copies)
    ex = excluded("raid_slice")
    bad = set(h.source_id[h.text_sha1.isin(ex)])
    info["excluded_sources"] = len(bad)
    h = h[~h.source_id.isin(bad)]
    clean_sha = set(h.text_sha1[h.attack == "none"])
    info["clean_unchecked_for_overlap"] = len(clean_sha - set(sp.index))
    # leaks against everything we trained or calibrated on, under both leak indexes
    leaked = np.zeros(len(h), bool)
    for name in LEAK_INDEXES:
        lk = LeakIndex.load(SSD / "bench" / name).check_texts(h.text.reset_index(drop=True))
        leaked |= (lk.leak_near & lk.leak_split.isin(LEAK_SPLITS)).values
    info["leaked_rows"] = int(leaked.sum())
    h = h[~leaked].reset_index(drop=True)
    w = split_windows(h.text)
    h = h[h.index.isin(set(w.tix))].reset_index(drop=True)
    w = split_windows(h.text)
    info |= {"rows": len(h), "sources": int(h.source_id.nunique()),
             "clean": int((h.attack == "none").sum()), "windows": len(w)}
    OUT.mkdir(parents=True, exist_ok=True)
    h[["text_sha1", "source_id", "attack", "text"]].to_parquet(OUT / "raid_wide.parquet", index=False)
    from .textnorm import repair_glue

    key = [f"rw|{s}|{i}" for s, i in zip(h.text_sha1.values[w.tix.values], w.groupby("tix").cumcount())]
    x = pd.concat([pd.DataFrame({"key": key, "part": "rwv1", "text": w.text.values}),
                   pd.DataFrame({"key": key, "part": "rwv2", "text": w.text.map(repair_glue).values})])
    x.to_parquet(OUT / "raid_fix.parquet", index=False)
    (OUT / "raid_wide.json").write_text(json.dumps(info, indent=1))
    print(f"[humanise2] {info}")


def fix() -> None:
    """Everything prepare-fix tokenises: stage 1's humanised and fresh windows plus the RAID set."""
    a = pd.read_parquet(H1.OUT / "choose_fix.parquet")
    b = pd.read_parquet(OUT / "raid_fix.parquet")
    x = pd.concat([a, b], ignore_index=True)
    x.to_parquet(OUT / "fix.parquet", index=False)
    print(f"[humanise2] fix windows {x.part.value_counts().to_dict()}")


def runs() -> str:
    return json.dumps({n: RECIPE | {"seed": s} for n, s in zip(names(), SEEDS)})


# ------------------------------------------------------------------------------ weights check
def verify(name: str, d: str) -> dict:
    """Score VERIFY_N humanised and VERIFY_N fresh-human windows with the staged weights on the
    Mac (fp32) and compare with the scores saved on Modal (docs 17.23.5, step 5)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .finetune import ai_logit
    from .robust import SCORES

    w = pd.read_parquet(H1.OUT / "choose_fix.parquet")
    w = pd.concat([w[w.part == p].sample(VERIFY_N, random_state=SEED) for p in ("h1v2", "fv2")])
    saved = pd.concat([pd.read_parquet(SCORES / name / f"{p}.parquet") for p in ("h1v2", "fv2")]
                      ).set_index("key").logit
    tok = AutoTokenizer.from_pretrained(d)
    m = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for t in w.text:
            z = m(**tok(t, return_tensors="pt", truncation=True, max_length=512)).logits
            out.append(float(ai_logit(z)[0]))
    diff = np.abs(np.array(out) - saved[w.key].values)
    sha = hashlib.sha256(open(f"{d}/model.safetensors", "rb").read()).hexdigest()
    r = {"name": name, "median": float(np.median(diff)), "max": float(diff.max()), "sha256": sha,
         "ok": bool(np.median(diff) <= VERIFY_MEDIAN and diff.max() <= VERIFY_MAX)}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "verify.json"
    v = json.loads(p.read_text()) if p.exists() else {}
    v[name] = r
    p.write_text(json.dumps(v, indent=1))
    print(f"[humanise2] {r}")
    return r


# ------------------------------------------------------------------------------ rule
def rw_rates(name: str) -> dict:
    """False flags on the widened RAID humans at the model's own 1 % and 5 % points: all rows
    (the rule) and clean rows only (reported)."""
    from .robust import SCORES, cal_table, calibrate

    if name == "A":
        c = calibrate(cal_table(), pd.read_parquet(SCORES / "A" / "cal.parquet").set_index("key").logit)
        fused, th, part = c["fused"], dict(c["thresholds"]), "rwv1"
    else:
        (fused, th), part = H1.v2_rule(name), "rwv2"
    s = H1.text_means(fused, pd.read_parquet(SCORES / name / f"{part}.parquet"))
    s.index = s.index.str.split("|").str[1]
    rw = pd.read_parquet(OUT / "raid_wide.parquet").set_index("text_sha1")
    s = s.reindex(rw.index)
    assert s.notna().all(), f"{name}: widened RAID texts without scores"
    clean = (rw.attack == "none").values
    return {"fpr1": float((s >= th[0.01]).mean()), "fpr5": float((s >= th[0.05]).mean()),
            "clean_fpr1": float((s[clean] >= th[0.01]).mean()),
            "clean_fpr5": float((s[clean] >= th[0.05]).mean()),
            "n": int(len(s)), "n_clean": int(clean.sum()), "n_sources": int(rw.source_id.nunique())}


def dev_flags(R: dict, meta: pd.DataFrame, name: str) -> np.ndarray:
    """Per choosing text (meta order): flagged at the model's 1 % point, as step2.measure does."""
    from .robust import SCORES, cal_table, calibrate

    c = calibrate(cal_table(), pd.read_parquet(SCORES / name / "cal.parquet").set_index("key").logit)
    x = pd.read_parquet(SCORES / name / "dev.parquet")
    s = pd.Series(c["fused"](x.logit.values)).groupby(x.key.str.rsplit("|", n=1).str[0].values).mean()
    ix = meta.kind + "|" + meta.id + "|" + meta.llm
    s = s.reindex(ix.values).values
    assert not np.isnan(s).any()
    return s >= R[name]["thresholds"]["0.01"]


def edited_gain_ci(f: np.ndarray, fa: np.ndarray, meta: pd.DataFrame, b: int = 1000) -> list:
    """95 % interval of edited AI (mean of six kinds) minus live's, resampling papers."""
    from .stage1 import EDITED

    rng, ids = np.random.default_rng(SEED), meta.id.unique()
    code = pd.Categorical(meta.id, categories=ids).codes
    km = [(meta.kind == k).values for k in EDITED]
    d = []
    for _ in range(b):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[code]
        d.append(np.mean([np.average(f[m], weights=w[m]) - np.average(fa[m], weights=w[m]) for m in km]))
    return np.quantile(d, [.025, .975]).tolist()


def _mean(rs: list[dict]) -> dict:
    """Plain mean of the numbers the checks read."""
    m = lambda f: float(np.mean([f(r) for r in rs]))  # noqa: E731
    kinds = {k: m(lambda r, k=k: r["kinds@1"][k]) for k in rs[0]["kinds@1"]}
    return {"polished@1": m(lambda r: r["polished@1"]), "edited_ai@1": m(lambda r: r["edited_ai@1"]),
            "kinds@1": kinds,
            "raid": {k: m(lambda r, k=k: r["raid"][k]) for k in ("auroc", "tpr1", "fpr1", "fpr5")},
            "humanised_ai@1": m(lambda r: r["humanised_ai@1"]),
            "humanised_gain": m(lambda r: r["humanised_gain"]),
            "humanised_human@1": m(lambda r: r["humanised_human@1"]),
            "polished_ai_without_claude_instant": m(lambda r: r["polished_ai_without_claude_instant"])}


def worst_checks(r: dict, live: dict) -> dict[str, bool]:
    """Rule part 2 (docs 17.23.2): every seed within the looser limits; no interval conditions."""
    e, W = 1e-9, WORST
    k, lk, rr, lr = r["kinds@1"], live["kinds@1"], r["raid"], live["raid"]
    return {
        "polished human ≤ 7.0 %": r["polished@1"] <= W["polished_max"] + e,
        "edited AI ≥ live + 3": r["edited_ai@1"] - live["edited_ai@1"] >= W["edited_gain"] - e,
        "unedited AI ≥ live − 5": k["direct_prompt"] >= lk["direct_prompt"] - W["unedited_drop"] - e,
        "RAID AUROC ≥ live − 0.008": rr["auroc"] >= lr["auroc"] - W["auroc_drop"] - e,
        "RAID AI caught ≥ live − 5": rr["tpr1"] >= lr["tpr1"] - W["tpr_drop"] - e,
        "RAID human, 1 % point ≤ 2 % or live + 1":
            rr["fpr1"] <= max(W["fpr1"][0], lr["fpr1"] + W["fpr1"][1]) + e,
        "RAID human, 5 % point ≤ 7 % or live + 2":
            rr["fpr5"] <= max(W["fpr5"][0], lr["fpr5"] + W["fpr5"][1]) + e,
        "polished AI ≥ live − 6": k["paraphrase_polish_llm"]
            >= lk["paraphrase_polish_llm"] - W["polished_ai_drop"] - e,
        "humanised AI ≥ live + 5": r["humanised_gain"] >= W["humanised_gain"] - e,
        "humanised human ≤ 7.0 %": r["humanised_human@1"] <= W["humanised_human_max"] + e}


def ship_pick(R: dict, seeds: list[str], mean_edited: float) -> str | None:
    """Rule part 3: among seeds passing all seven strict checks alone, the one whose edited AI is
    closest to the three-seed mean; ties to the lower seed number."""
    ok = [n for n in seeds if all(R[n]["checks"].values())]
    return min(ok, key=lambda n: (abs(R[n]["edited_ai@1"] - mean_edited), int(n[1:]))) if ok else None


def decide(R: dict, mean: dict, seeds: list[str]) -> dict:
    mean_ok = all(mean["checks"].values())
    worst_ok = all(all(R[n]["worst"].values()) for n in seeds)
    pick = ship_pick(R, seeds, mean["edited_ai@1"])
    ships = pick if (mean_ok and worst_ok) else None
    return {"mean_passes": mean_ok, "worst_seed_passes": worst_ok, "ship_pick": pick, "ships": ships}


def report(out: str) -> None:
    from .step2 import measure

    new, old = names(), names(OLD)
    from .robust import live_bench

    rb = live_bench("choose")["raid_slice"]
    assert ((rb.domain == "abstracts") & (rb.label == 0) & (rb.attack == "none")).sum() == RAID_CLEAN_N
    R, meta = measure(new + old + ["V2"], live_rule=("A",))
    hf = {n: H1.hum_flags(n) for n in R}
    for n in R:
        R[n] |= H1.hum_checks(hf[n], hf["A"])
        R[n]["raid_wide"] = rw_rates(n)      # reported only: check 4 reads the 224 clean texts
        R[n]["polished_ai_without_claude_instant"] = H1.without(
            R[n], meta, "paraphrase_polish_llm", "Claude-instant")
    for n in R:
        R[n]["checks"] = H1.all_checks(R[n], R["A"])
        R[n]["worst"] = worst_checks(R[n], R["A"])
    flags = {n: dev_flags(R, meta, n) for n in ["A", *new, *old]}
    M = {}
    for lab, grp in (("mean3", new), ("mean5", new + old)):
        m = _mean([R[n] for n in grp])
        m["edited_gain_ci"] = edited_gain_ci(np.mean([flags[n] for n in grp], 0), flags["A"], meta)
        f = hf[grp[0]].copy()
        f["flag1"] = np.mean([hf[n].set_index("key").flag1.reindex(f.key).values.astype(float)
                              for n in grp], 0)
        m["humanised_gain_ci"] = H1.hum_checks(f, hf["A"])["humanised_gain_ci"]
        m["checks"] = H1.all_checks(m, R["A"])
        M[lab] = m
    D = decide(R, M["mean3"], new)
    _write(R, M, D, meta, out)


def _spread(R: dict, grp: list[str], f) -> str:
    v = [f(R[n]) for n in grp]
    return f"{100 * (max(v) - min(v)):.1f}"


def _write(R: dict, M: dict, D: dict, meta: pd.DataFrame, out: str) -> None:
    from .fourclass import KINDS

    new, old = names(), names(OLD)
    cols = ["A", *new, "mean3", *old, "mean5", "V2"]
    X = R | M
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    ci = lambda q: f"{100 * q[0]:+.1f} to {100 * q[1]:+.1f}"  # noqa: E731
    yn = lambda b: "yes" if b else "**no**"  # noqa: E731
    row = lambda lab, fn, cs=cols: f"| {lab} | " + " | ".join(fn(X[n]) for n in cs) + " |"  # noqa: E731
    head = lambda cs: ["| | " + " | ".join(cs) + " |", "|" + "---|" * (len(cs) + 1)]  # noqa: E731
    rw = R["A"]["raid_wide"]
    nh = RAID_CLEAN_N
    cnt_ = lambda q: f"{100 * q:.1f} ({q * nh:.3g}/{nh})"  # noqa: E731  (a mean may be fractional)
    pol = (meta.kind == "paraphrase_polish_human").values
    L = ["# Humanised AI text: three fresh seeds of the stage 1 recipe", "",
         "Rule: docs sections 17.23.2 and 17.24, fixed before any training or scoring. The verdict "
         "reads H16, H17 and H18 only (mean3 = their mean); H14, H15 and the five-seed mean (mean5) "
         "are reported outside the rule. A is the live model (2026.12.4) as deployed. % flagged as "
         "AI at each model's own 1 % point unless stated. Check 4's RAID human rates read stage 1's "
         f"{nh} clean RAID humans (docs 17.24), so one text still moves a rate by "
         f"{100 / nh:.2f} points; counts are shown next to them. The widened set ({rw['n']} texts "
         f"from {rw['n_sources']} sources, clean plus attacked) is reported outside the rule. No "
         "final-test text and no test set B was scored.", "",
         f"**Mean of three passes all seven checks:** {'yes' if D['mean_passes'] else 'no'}. "
         f"**Every seed within the worst-seed limit:** {'yes' if D['worst_seed_passes'] else 'no'}. "
         f"**Seed that would ship:** {D['ship_pick'] or 'none passes alone'}. "
         f"**Ships: {D['ships'] or 'nothing, 2026.12.4 stays'}.**", ""]
    L += head(cols)
    L += [row(f"**polished human** (n {pol.sum()})", lambda r: pc(r["polished@1"])),
          row("**edited AI, mean of six kinds**", lambda r: pc(r["edited_ai@1"])),
          row("change against live, 95 % interval", lambda r: ci(r["edited_gain_ci"])),
          row("**unedited AI**", lambda r: pc(r["kinds@1"]["direct_prompt"])),
          row("**polished AI**", lambda r: pc(r["kinds@1"]["paraphrase_polish_llm"])),
          row("RAID abstracts (choose half), AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
          row("RAID AI caught", lambda r: pc(r["raid"]["tpr1"])),
          row(f"RAID human, 1 % point (texts of {nh} clean)", lambda r: cnt_(r["raid"]["fpr1"])),
          row(f"RAID human, 5 % point (texts of {nh} clean)", lambda r: cnt_(r["raid"]["fpr5"])),
          row(f"**humanised AI** (n {R['A']['n_hum_ai']})", lambda r: pc(r["humanised_ai@1"])),
          row("change against live, 95 % interval", lambda r: ci(r["humanised_gain_ci"])),
          row(f"**humanised human** (n {R['A']['n_hum_human']})", lambda r: pc(r["humanised_human@1"]))]
    L += [row(c, lambda r, c=c: yn(r["checks"][c])) for c in R["A"]["checks"]]
    L += [row("**all seven checks**", lambda r: "yes" if all(r["checks"].values()) else "no"), "",
          "## Worst-seed limit (rule part 2)", ""]
    L += head(["A", *new, *old])
    L += [row(c, lambda r, c=c: yn(r["worst"][c]), ["A", *new, *old]) for c in R["A"]["worst"]]
    five = new + old
    L += ["", "## Reported outside the rule", ""]
    L += head(cols)
    L += [row("polished AI, without Claude-instant", lambda r: pc(r["polished_ai_without_claude_instant"])),
          row("check 5 without Claude-instant (≥ live − 3)", lambda r: yn(
              r["polished_ai_without_claude_instant"] >= R["A"]["polished_ai_without_claude_instant"] - 0.03 - 1e-9))]
    sub = ["A", *new, *old, "V2"]
    L += ["", "| | " + " | ".join(sub) + " |", "|" + "---|" * (len(sub) + 1)]
    L += [row(f"RAID human, 1 % point, widened clean + attacked (n {rw['n']})",
              lambda r: f"{pc(r['raid_wide']['fpr1'])} ({round(r['raid_wide']['fpr1'] * rw['n'])})", sub),
          row(f"RAID human, 5 % point, widened clean + attacked (n {rw['n']})",
              lambda r: f"{pc(r['raid_wide']['fpr5'])} ({round(r['raid_wide']['fpr5'] * rw['n'])})", sub),
          row(f"RAID human, 1 % point, widened clean only (n {rw['n_clean']}, the same texts as check 4)",
              lambda r: pc(r["raid_wide"]["clean_fpr1"]), sub),
          row("RAID human, 5 % point, widened clean only", lambda r: pc(r["raid_wide"]["clean_fpr5"]), sub),
          row("humanised human, 5 % point", lambda r: pc(r["humanised_human@5"]), sub),
          row(f"fresh pool humans, 1 % point (n {R['A']['n_fresh']})", lambda r: pc(r["fresh@1"]), sub),
          row("fresh pool humans, 5 % point", lambda r: pc(r["fresh@5"]), sub),
          row("polished human, 5 % point", lambda r: pc(r["polished@5"]), sub),
          row("our own polished calibration texts", lambda r: pc(r["own_cal_polished@1"]), sub)]
    cnt = meta.kind.value_counts()
    L += [row(f"{lab} (n {cnt[k]})", lambda r, k=k: pc(r["kinds@1"][k]), sub)
          for k, lab in KINDS.items() if k in cnt]
    L += ["", "## Spread between seeds (highest minus lowest, points)", "",
          "| | H16-H18 | all five |", "|---|---|---|"]
    for lab, f in (("polished human", lambda r: r["polished@1"]),
                   ("edited AI", lambda r: r["edited_ai@1"]),
                   ("unedited AI", lambda r: r["kinds@1"]["direct_prompt"]),
                   ("polished AI", lambda r: r["kinds@1"]["paraphrase_polish_llm"]),
                   ("RAID AI caught", lambda r: r["raid"]["tpr1"]),
                   ("RAID human, 5 % point (224 clean)", lambda r: r["raid"]["fpr5"]),
                   ("humanised AI", lambda r: r["humanised_ai@1"]),
                   ("humanised human", lambda r: r["humanised_human@1"])):
        L.append(f"| {lab} | {_spread(R, new, f)} | {_spread(R, five, f)} |")
    L.append("")
    print("\n".join(L))
    with open(f"{out}.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(f"{out}.json", "w") as fh:
        json.dump({"decision": D, "recipe": RECIPE, "seeds": SEEDS, "worst": WORST,
                   "models": R, "means": M}, fh, indent=1, default=float)


# ------------------------------------------------------------------------------ staging calibration
STAGING_ROOT = "datasets/staging_models/humanise2-20261226/models"   # relative to the data root


def calibration(name: str, version: str, eligible: bool, note: str) -> dict:
    """A staging calibration.json for one model (docs 17.26): the score map, fusion and thresholds
    exactly as the round judged it (robust.calibrate, the procedure of 2026.12.4, plus the
    polished-calibration limit), operating points measured on split=test academic windows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    from .paths import WINDOWS
    from .robust import SCORES, cal_table
    from .train import (MB_FEATURES, TARGET_FPRS, fit_modernbert, group_bootstrap, sigmoid,
                        threshold_at_fpr)

    cal = cal_table()
    d = cal.assign(logit=cal.win_id.map(pd.read_parquet(SCORES / name / "cal.parquet")
                                        .set_index("key").logit))
    assert d.logit.notna().all()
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
    pool = pd.Series(np.where(h.split == "calib", "academic:" + h.source, "unfamiliar"), index=h.index)
    hs = pd.Series(fused(h.logit.values), index=h.index)
    th = {t: max(threshold_at_fpr(g.values, t) for _, g in hs.groupby(pool)) for t in TARGET_FPRS}
    # the round's rule: the 1 % point is raised until it holds 5 % on polished calibration humans
    cp = fused(pd.read_parquet(SCORES / name / "calp.parquet").logit.values)
    plain = dict(th)
    th[0.01] = max(th[0.01], threshold_at_fpr(cp, H1.step2.POLISHED_CAL_MAX))
    th[0.05] = min(th[0.05], th[0.01])
    # check against the thresholds the report used
    fu2, th2 = H1.v2_rule(name)
    assert all(abs(th[t] - th2[t]) < 1e-12 for t in TARGET_FPRS), "thresholds differ from the report"
    # operating points on split=test, academic, no attack, English (as train.py measures them)
    x = pd.read_parquet(SCORES / name / "testv2.parquet").set_index("key").logit
    w = pd.read_parquet(WINDOWS / "windows_reduced.parquet", columns=["win_id", "group_id", "label"])
    test = w[w.win_id.isin(x.index)].copy()
    assert len(test) == len(x)
    test["fused"] = fused(x.reindex(test.win_id).values)
    ops = []
    for t in TARGET_FPRS:
        m = group_bootstrap(test, (test.fused.values >= th[t]).astype(int))
        ops.append({"target_fpr": t, "threshold": th[t], **m,
                    "threshold_before_polished_limit": plain[t],
                    "calib_fpr": float((hs.values >= th[t]).mean()),
                    "calib_fpr_by_pool": {r: float((g.values >= th[t]).mean())
                                          for r, g in hs.groupby(pool)},
                    "n_calib_human": int(len(hs)),
                    "polished_calib_fpr": float((cp >= th[t]).mean())})
    dense = lambda p: {"features": MB_FEATURES,  # noqa: E731
                       "scaler": {"mean": p.named_steps["scaler"].mean_.tolist(),
                                  "std": p.named_steps["scaler"].scale_.tolist()},
                       "coef": p.named_steps["clf"].coef_[0].tolist(),
                       "intercept": float(p.named_steps["clf"].intercept_[0])}
    from .paths import SSD as root

    rel = f"{STAGING_ROOT}/{name}"
    sha = hashlib.sha256(open(root / rel / "model.safetensors", "rb").read()).hexdigest()
    from datetime import datetime, timezone

    return {
        "version": version,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "eligible": eligible,
        "notes": note,
        "window": {"words": 400, "overlap": 50, "max_tokens": 512, "normaliser_version": 2,
                   "normalisation": "research/data/pipeline/textnorm.py version 2: "
                                    "repair_glue(normalise(text)) (docs section 16.2)"},
        "detectors": {"modernbert": {
            "model": rel, "revision": "", "model_sha256": sha,
            "base_model": "GeorgeDrayson/modernbert-ai-detection",
            "base_revision": "08f218f1d05791ad99c26ede421f69c781a50360",
            "num_labels": 4, "ai_classes": [2, 3], **dense(mb),
            "output": "P(AI) = sigmoid(intercept + coef . ((x - mean) / std))",
            "feature_definitions": "logit = logsumexp(z[2], z[3]) - logsumexp(z[0], z[1]) of the "
                                   "four-class head (pipeline.finetune.ai_logit), tokenizer "
                                   "truncation max_length = max_tokens"}},
        "fusion": {"detectors": ["modernbert"], "coef": fusion.coef_[0].tolist(),
                   "intercept": float(fusion.intercept_[0]),
                   "output": "P(AI) = sigmoid(intercept + sum(coef[i] * P_i(AI)))",
                   "fitted_on": "out-of-fold detector probabilities (5-fold GroupKFold), train "
                                "split of the pre-registered calibration windows (pipeline.robust."
                                "calibrate, the procedure of 2026.12.4)"},
        "detectors_outside_fusion": {
            "lm_features_gpt2": "left out: not part of the verdict; the app shows its uncalibrated "
                                "default score, if any",
            "classical_tfidf": "left out: not part of the verdict; unavailable with this file"},
        "operating_points": ops,
        "scope": "academic",
        "operating_points_measured_on": (
            "split=test, academic register only, no attack, English (windows, normaliser "
            "version 2). Thresholds: the stricter of the target FPR on split=calib human academic "
            "windows of each source and on held-aside unseen-domain academic human windows "
            "(robust.calibrate, as 2026.12.4), then the 1 % point raised until it flags at most "
            "5 % of the polished calibration humans and the 5 % point capped at the 1 % point "
            "(the round's rule, docs 17.21 and 17.24). Nothing was tuned for this test."),
    }


def write_calibration(name: str, version: str, eligible: bool, note: str) -> None:
    c = calibration(name, version, eligible, note)
    d = DATASETS / "staging_calibration" / version
    d.mkdir(parents=True, exist_ok=True)
    (d / "calibration.json").write_text(json.dumps(c, indent=1))
    print(f"[humanise2] -> {d / 'calibration.json'}")
    for o in c["operating_points"]:
        print({k: o[k] for k in ("target_fpr", "threshold", "sensitivity", "specificity",
                                 "n_human", "n_ai", "calib_fpr", "polished_calib_fpr")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["raid-wide", "fix", "runs", "verify", "report", "calibration"])
    ap.add_argument("--version")
    ap.add_argument("--note", default="")
    ap.add_argument("--not-eligible", action="store_true")
    ap.add_argument("--out", default="reports/humanise_seeds")
    ap.add_argument("--name")
    ap.add_argument("--dir")
    a = ap.parse_args()
    if a.cmd == "raid-wide":
        raid_wide()
    elif a.cmd == "fix":
        fix()
    elif a.cmd == "runs":
        print(runs())
    elif a.cmd == "verify":
        verify(a.name, a.dir)
    elif a.cmd == "calibration":
        write_calibration(a.name, a.version, not a.not_eligible, a.note)
    else:
        report(a.out)
