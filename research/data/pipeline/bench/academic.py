"""Academic-only view: two calibrations side by side on academic text, and the price elsewhere.

    python -m pipeline.bench.academic --old 2026.12.3 --new 2026.12.4 \
        [--bench-run offline-2026.12.3]

Reads saved scores only; no model is run.
- Benchmarks: per-text scores of an offline re-score run (`SSD/bench/runs/<run>/scores`). The
  fused score is a function of ModernBERT alone in both calibrations; when the two fusion maps
  are identical the same per-text scores serve both, and only the thresholds differ (checked;
  the script stops otherwise). Independent view: texts matching our train / calib / calib_ood /
  calib_x windows are left out (pipeline.bench.metrics.LEAK_SPLITS).
- Academic subsets: RAID `abstracts`; DetectRL `arxiv` (genre of AI rows recovered by
  pipeline.bench.detectrl_domain); MAGE `sci_gen` (SciGen scientific writing) and `pubmed`
  (PubMedQA, MAGE's GPT-4 out-of-distribution testbed; reported apart, it is QA answers).
- Our held-out sets: the new calibration's scores.parquet (same windows and splits as the old).
- Price: non-academic human text (webtext, SEO, news, novel, wiki, informal; and the benchmarks'
  non-academic humans).
Writes reports/academic_<old>_vs_<new>.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import CALIBRATION, SSD
from . import detectrl_domain
from .metrics import LEAK_SPLITS, auroc

REPORTS = Path(__file__).resolve().parents[2] / "reports"
PUBLISHED = SSD / "calibration"
ACADEMIC = {"raid_slice": ["abstracts"], "detectrl": ["arxiv"], "mage": ["sci_gen", "pubmed"]}
NAMES = {("raid_slice", "abstracts"): "RAID abstracts", ("detectrl", "arxiv"): "DetectRL arXiv",
         ("mage", "sci_gen"): "MAGE SciGen (not independent)",
         ("mage", "pubmed"): "MAGE PubMedQA, GPT-4 OOD (not independent)"}
# attack families on the AI side
FAMILY = {
    "paraphrase_polish_llm": "LLM-polished", "paraphrase_back_translation_llm": "back-translated",
    "paraphrase_dipper_llm": "paraphrased (DIPPER)", "paraphrase": "paraphrased",
    "paraphrase_gpt35": "paraphrased (GPT-3.5)",
    "prompt_few_shot": "prompt attack", "prompt_SICO": "prompt attack",
    "adversarial_character_llm": "character / word perturbation",
    "adversarial_word_llm": "character / word perturbation",
    "adversarial_character_word_llm": "character / word perturbation",
}
HUMAN_ATTACK = {"paraphrase_polish_human": "human, LLM-polished",
                "paraphrase_back_translation_human": "human, back-translated",
                "paraphrase_dipper_human": "human, paraphrased (DIPPER)",
                "adversarial_character_human": "human, perturbed",
                "adversarial_word_human": "human, perturbed",
                "adversarial_character_word_human": "human, perturbed"}
BANDS = [(0, 100), (101, 200), (201, 10**9)]


def cal_path(v: str) -> Path:
    p = PUBLISHED / v / "calibration.json"
    return p if p.exists() else CALIBRATION / v / "calibration.json"


def thresholds(cal: dict) -> dict[float, float]:
    return {o["target_fpr"]: o["threshold"] for o in cal["operating_points"]}


def rate(s: np.ndarray, t: float) -> float | None:
    s = s[~np.isnan(s)]
    return None if len(s) == 0 else float((s >= t).mean())


def block(h: np.ndarray, a: np.ndarray, th: dict) -> dict:
    """AUROC, TPR on AI, FPR on humans at each threshold (None where a side is empty)."""
    y = np.r_[np.zeros(len(h)), np.ones(len(a))]
    r = {"n_human": int(len(h)), "n_ai": int(len(a)),
         "auroc": auroc(y, np.r_[h, a]) if len(h) and len(a) else None}
    for f, t in th.items():
        r[f"tpr@{f}"] = rate(a, t)
        r[f"fpr@{f}"] = rate(h, t)
    return r


def _band(n: pd.Series) -> pd.Series:
    out = pd.Series("", index=n.index, dtype=object)
    for lo, hi in BANDS:
        out[(n >= lo) & (n <= hi)] = f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}"
    return out


def load_bench(run: str) -> dict[str, pd.DataFrame]:
    out = {}
    dom = detectrl_domain.domains(SSD / "bench_cache").set_index("text_id").domain
    for b in ACADEMIC:
        d = pd.read_parquet(SSD / "bench" / "runs" / run / "scores" / b)
        d = d[~d.leak_split.isin(LEAK_SPLITS) & d.fused.notna()].copy()
        if b == "detectrl":
            d["domain"] = d.text_id.map(dom).fillna("")
        d["band"] = _band(d.n_words)
        out[b] = d
    return out


def bench_rows(benches: dict, th: dict) -> dict:
    res = {}
    for b, d in benches.items():
        for dm in ACADEMIC[b]:
            x = d[d.domain == dm]
            hc = x[(x.label == 0) & (x.attack == "none")].fused.values
            ai = x[x.label == 1]
            r = {"overall": block(hc, ai.fused.values, th),
                 "attacked_humans": block(x[(x.label == 0) & (x.attack != "none")].fused.values,
                                          np.array([]), th)}
            fam = ai.attack.map(lambda a: "clean" if a == "none" else FAMILY.get(a, a))
            r["ai_by_attack"] = {k: block(hc, g.fused.values, th) for k, g in ai.groupby(fam)}
            r["ai_by_generator"] = {k: block(hc, g.fused.values, th)
                                    for k, g in ai.groupby("generator") if len(g) >= 30}
            # length bands: AI and clean humans of the same band
            r["by_length"] = {k: block(x[(x.label == 0) & (x.attack == "none") &
                                         (x.band == k)].fused.values,
                                       ai[ai.band == k].fused.values, th)
                              for k in sorted(x.band.unique())}
            hum_att = x[(x.label == 0) & (x.attack != "none")]
            r["humans_by_attack"] = {
                k: block(g.fused.values, np.array([]), th)
                for k, g in hum_att.groupby(hum_att.attack.map(lambda a: HUMAN_ATTACK.get(a, a)))}
            res[f"{b}:{dm}"] = r
    return res


def bench_nonacademic(benches: dict, th: dict) -> dict:
    res = {}
    for b, d in benches.items():
        x = d[(d.label == 0) & (d.attack == "none") & ~d.domain.isin(ACADEMIC[b]) &
              d.domain.ne("")]
        for dm, g in x.groupby("domain"):
            if len(g) >= 50:
                res[f"{b}:{dm}"] = block(g.fused.values, np.array([]), th)
    return res


def ours_rows(sc: pd.DataFrame, th: dict) -> dict:
    acad, clean = sc.register == "academic", sc.attack == "none"
    res = {}
    t = sc[(sc.split == "test") & acad & clean]
    res["in-domain test (academic)"] = block(t[t.label == 0].fused.values,
                                             t[t.label == 1].fused.values, th)
    u = sc[(sc.split == "unseen_domain") & acad]
    res["unseen domain (academic, held-out half)"] = block(
        u[u.label == 0].fused.values, u[u.label == 1].fused.values, th)
    g = sc[(sc.split == "unseen_gen") & acad]
    res["unseen generator (academic)"] = block(t[t.label == 0].fused.values,
                                               g[g.label == 1].fused.values, th)
    adv = sc[(sc.split == "adversarial") & acad]
    hum_t = t[t.label == 0].fused.values
    res["adversarial (academic), all"] = block(hum_t, adv[adv.label == 1].fused.values, th)
    for k, gg in adv[adv.label == 1].groupby("attack"):
        res[f"adversarial: {k}"] = block(hum_t, gg.fused.values, th)
    ah = adv[adv.label == 0]
    for k, gg in ah.groupby("generator"):
        res[f"adversarial humans: {k}"] = block(gg.fused.values, np.array([]), th)
    for lo, hi in [(0, 100), (101, 200), (201, 300), (301, 10**9)]:
        inb = t[(t.n_words >= lo) & (t.n_words <= hi)]
        lab = f"{lo}-{hi}" if hi < 10**9 else f">{lo - 1}"
        res[f"in-domain test, {lab} words"] = block(inb[inb.label == 0].fused.values,
                                                    inb[inb.label == 1].fused.values, th)
    # academic2 (second fine-tune data): held-out paragraphs of dated papers / thesis abstracts
    a2 = sc[(sc.source == "acad2") & sc.split.isin(["test", "unseen_domain", "unseen_gen"])]
    if len(a2):
        h_orig = sc[sc.split.isin(["test", "unseen_domain"]) & (sc.label == 0) & clean &
                    sc.source.isin(["pes2o_x", "theses_fr", "acad2"])].fused.values
        res["academic2: humans, original (pes2o_x + theses + acad2 originals, held out)"] = \
            block(h_orig, np.array([]), th)
        names = {"llm_polish_light": "humans, lightly LLM-polished (label human)",
                 "llm_rewrite": "AI: thorough LLM rewrite of a human paragraph",
                 "llm_paraphrase": "AI: paraphrase of AI text",
                 "back_translation": "AI: back-translated (pt/de)"}
        for k, g in a2[a2.attack != "none"].groupby("attack"):
            lab = names.get(k, k)
            res[f"academic2: {lab}"] = (block(g.fused.values, np.array([]), th) if k ==
                                        "llm_polish_light" else block(h_orig, g.fused.values, th))
        sec = a2[(a2.label == 1) & (a2.attack == "none")]
        for k, g in sec.groupby(np.where(sec.split == "unseen_gen", "held-out grok-4.3",
                                         "seen generators")):
            res[f"academic2: AI sections from title/outline, {k}"] = block(h_orig, g.fused.values, th)
    hum = sc[(sc.label == 0) & acad & clean & sc.split.isin(["test", "unseen_domain"])]
    for k, gg in hum.groupby("source"):
        res[f"held-out academic humans: {k}"] = block(gg.fused.values, np.array([]), th)
    return res


def ours_nonacademic(sc: pd.DataFrame, th: dict) -> dict:
    res = {}
    x = sc[sc.split == "test_x"]
    for k, g in x.groupby("domain"):
        res[f"held-out {k}"] = block(g.fused.values, np.array([]), th)
    res["held-out new genres, all"] = block(x.fused.values, np.array([]), th)
    inf = sc[(sc.split == "test") & (sc.register == "informal") & (sc.label == 0)]
    res["informal humans (test)"] = block(inf.fused.values, np.array([]), th)
    oth = sc[(sc.split == "unseen_domain") & (sc.register == "other") & (sc.label == 0)]
    res["unseen-domain non-academic humans"] = block(oth.fused.values, np.array([]), th)
    for k, g in sc[sc.split.isin(["calib_x"])].groupby("domain"):
        res[f"calibration-side {k} (used for 2026.12.3 thresholds)"] = block(
            g.fused.values, np.array([]), th)
    return res


# ------------------------------------------------------------------------------- markdown
def _p(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def _a(x):
    return "–" if x is None else f"{x:.3f}"


def _pp(o, n, k):
    return f"{_p(o.get(k))} → {_p(n.get(k))}"


def table(old: dict, new: dict, kind: str = "both") -> list[str]:
    if kind == "human":
        L = ["| set | humans | FPR @1% point | FPR @5% point |", "|---|---|---|---|"]
        for k, o in old.items():
            n = new.get(k, {})
            L.append(f"| {k} | {o['n_human']} | {_pp(o, n, 'fpr@0.01')} | {_pp(o, n, 'fpr@0.05')} |")
        return L
    L = ["| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |",
         "|---|---|---|---|---|---|---|"]
    for k, o in old.items():
        n = new.get(k, {})
        au = (_a(o["auroc"]) if o["auroc"] == n.get("auroc") else
              f"{_a(o['auroc'])} → {_a(n.get('auroc'))}")
        L.append(f"| {k} | {o['n_human']} / {o['n_ai']} | {au} | "
                 f"{_pp(o, n, 'tpr@0.01')} | {_pp(o, n, 'fpr@0.01')} | "
                 f"{_pp(o, n, 'tpr@0.05')} | {_pp(o, n, 'fpr@0.05')} |")
    return L


def markdown(res: dict) -> str:
    vo, vn = res["old"], res["new"]
    th = res["thresholds"]
    L = [f"# Academic text: calibration {vo} → {vn}\n",
         f"Thresholds (fused scale): 1 % point {th[vo]['0.01']:.4f} → {th[vn]['0.01']:.4f}; "
         f"5 % point {th[vo]['0.05']:.4f} → {th[vn]['0.05']:.4f}. "
         + ("Both verdicts are ModernBERT alone with the same weights and the same fusion map, "
            "so AUROC is identical and only the operating points move. "
            if res.get("same_model", True) else
            "The two calibrations use different ModernBERT weights, so AUROC moves too (shown "
            "old → new where it differs); both sides are scored on the same texts and windows. ")
         + "Each cell is old → new. Benchmarks: independent view "
         f"(runs `{res['bench_run']}` → `{res.get('bench_run_new', res['bench_run'])}`, no "
         "model run). Human FPR on the benchmarks uses clean humans of the same subset.\n"]
    L += ["## 1. Benchmarks, academic subsets\n"]
    bo, bn = res["bench"][vo], res["bench"][vn]
    L += table({NAMES[tuple(k.split(':'))]: v["overall"] for k, v in bo.items()},
               {NAMES[tuple(k.split(':'))]: v["overall"] for k, v in bn.items()})
    for key in bo:
        nm = NAMES[tuple(key.split(":"))]
        L += [f"\n### {nm}\n", "AI side, by attack (against the subset's clean humans):\n"]
        L += table(bo[key]["ai_by_attack"], bn[key]["ai_by_attack"])
        if bo[key]["humans_by_attack"]:
            L += ["\nHuman text after an attack (should not be flagged):\n"]
            L += table(bo[key]["humans_by_attack"], bn[key]["humans_by_attack"], "human")
        L += ["\nBy length (words; AI and clean humans of the same band):\n"]
        L += table(bo[key]["by_length"], bn[key]["by_length"])
        L += ["\nBy generator (AI rows ≥ 30):\n"]
        L += table(bo[key]["ai_by_generator"], bn[key]["ai_by_generator"])
    L += ["\n## 2. Our academic held-out sets (windows)\n"]
    L += table(res["ours"][vo], res["ours"][vn])
    L += ["\n## 3. The price: non-academic human text\n",
          "Our held-out sets (windows; `calibration-side` rows were part of 2026.12.3's "
          "threshold choice, so they are not a fair test of 2026.12.3):\n"]
    L += table(res["ours_nonacademic"][vo], res["ours_nonacademic"][vn], "human")
    L += ["\nBenchmarks, clean non-academic humans (texts):\n"]
    L += table(res["bench_nonacademic"][vo], res["bench_nonacademic"][vn], "human")
    L += ["\n## Notes\n",
          "- DetectRL AI rows carry no genre; `pipeline.bench.detectrl_domain` recovers it from "
          "the files' block layout. The shuffled Varying_Length AI rows and the mixed "
          "human-attack files stay mostly unknown and are not in the arXiv subset "
          f"({res['detectrl_unknown']} DetectRL rows unknown in all).",
          "- MAGE is not independent of the base ModernBERT (trained on MAGE).",
          ("- Leak exclusions use the 2026.12.3 leak index (train, calib, calib_ood, calib_x)."
           if res.get("same_model", True) else
           "- Leak exclusions: a text is kept only if it is clean under both runs' leak indexes "
           "(2026.12.3 index for the old run, the rebuilt index with the second fine-tune's "
           "windows for the new run) and scored in both. The new model was scored on the "
           "academic subsets only, so the benchmarks' non-academic humans are not measured."),
          "- English only: windows that pipeline/lang.py finds not to be English (51 theses.fr "
          "windows in French) are left out of our held-out sets and of threshold choice.",
          "- The thesis and the AI notes PDF were not read or scored."]
    return "\n".join(L) + "\n"


def old_model_scores(sc: pd.DataFrame, cal_old: dict, version: str) -> pd.DataFrame:
    """The new window table scored with an older calibration (other weights): its own saved
    fused score where it has the window, else its ModernBERT map applied to that model's
    per-window logits (pipeline.features `modernbert_ft`)."""
    from .. import features as F
    from .rescore import sig, window_scores

    prev = pd.read_parquet(CALIBRATION / version / "scores.parquet", columns=["win_id", "fused"])
    lg = F.load("modernbert_ft").rename(columns={"logit_1_minus_0": "logit"})
    lg = lg[~lg.win_id.isin(prev.win_id)]
    w = pd.DataFrame({"text_sha1": lg.win_id.values, "logit": lg.logit.values,
                      "heuristic": np.nan})
    ws = window_scores(cal_old, w)
    m = pd.concat([prev, pd.DataFrame({"win_id": ws.text_sha1, "fused": ws.p_fused})])
    out = sc.drop(columns="fused").merge(m.drop_duplicates("win_id"), on="win_id", how="left")
    assert out.fused.notna().all(), "old model has no score for some windows"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="2026.12.3")
    ap.add_argument("--new", default="2026.12.4")
    ap.add_argument("--bench-run", default="offline-2026.12.3")
    ap.add_argument("--bench-run-new", default="",
                    help="re-score run of the new calibration when its model or fusion differs")
    a = ap.parse_args()
    cals = {v: json.loads(cal_path(v).read_text()) for v in (a.old, a.new)}
    fo, fn = cals[a.old]["fusion"], cals[a.new]["fusion"]
    mo, mn = cals[a.old]["detectors"]["modernbert"], cals[a.new]["detectors"]["modernbert"]
    same = (fo["detectors"] == fn["detectors"] and np.allclose(fo["coef"], fn["coef"]) and
            np.isclose(fo["intercept"], fn["intercept"]) and np.allclose(mo["coef"], mn["coef"])
            and np.allclose(mo["scaler"]["mean"], mn["scaler"]["mean"])
            and mo.get("model_sha256") == mn.get("model_sha256"))
    if not same and not a.bench_run_new:
        raise SystemExit("fusion maps or weights differ: re-score the benchmarks with the new "
                         "calibration (pipeline.bench.rescore) and pass --bench-run-new")
    th = {v: thresholds(c) for v, c in cals.items()}
    sc = pd.read_parquet(CALIBRATION / a.new / "scores.parquet")
    if "english" in sc:   # English only (pipeline/lang.py): some theses.fr abstracts are French
        sc = sc[sc.english.astype(bool)]
    if same:
        b = load_bench(a.bench_run)
        benches, scs = {a.old: b, a.new: b}, {a.old: sc, a.new: sc}
    else:
        bo, bn = load_bench(a.bench_run), load_bench(a.bench_run_new)
        for k in bo:   # the same texts on both sides: kept (not leaked, scored) in both runs
            both = set(bo[k].text_id) & set(bn[k].text_id)
            bo[k], bn[k] = bo[k][bo[k].text_id.isin(both)], bn[k][bn[k].text_id.isin(both)]
        benches = {a.old: bo, a.new: bn}
        scs = {a.old: old_model_scores(sc, cals[a.old], a.old), a.new: sc}
    dom = detectrl_domain.domains(SSD / "bench_cache")
    res = {"old": a.old, "new": a.new, "bench_run": a.bench_run,
           "bench_run_new": a.bench_run_new or a.bench_run, "same_model": bool(same),
           "thresholds": {v: {str(k): t for k, t in x.items()} for v, x in th.items()},
           "detectrl_unknown": int(dom.domain.eq("").sum()),
           "bench": {v: bench_rows(benches[v], th[v]) for v in th},
           "bench_nonacademic": {v: bench_nonacademic(benches[v], th[v]) for v in th},
           "ours": {v: ours_rows(scs[v], th[v]) for v in th},
           "ours_nonacademic": {v: ours_nonacademic(scs[v], th[v]) for v in th}}
    stem = REPORTS / f"academic_{a.old}_vs_{a.new}"
    Path(f"{stem}.json").write_text(json.dumps(res, indent=1))
    Path(f"{stem}.md").write_text(markdown(res))
    print(f"report -> {stem}.md")


if __name__ == "__main__":
    main()
