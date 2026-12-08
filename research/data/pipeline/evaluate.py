"""Step 4: evaluation report from cached scores + calibration.json.

    python -m pipeline.evaluate [--version 2026.12.0]

Writes reports/eval_<version>.json, reports/eval_<version>.md (tables pasted into
docs/research-data_calibration.md) and fills calibration.json["eval"] with a summary.

Test sets (windows; thresholds always come from calibration.json, i.e. from calib humans):
    in_domain        split=test, academic, no attack (human + AI)
    in_domain_full   in_domain restricted to full 400-word windows
    unseen_domain    split=unseen_domain (held-out academic fields + non-academic genres)
    unseen_gen       split=unseen_gen AI  +  in_domain human windows as negatives
                     (DetectRL-X and MAGE-OOD humans in that split are included too)
    adversarial      split=adversarial (human and AI, attacked)  +  in_domain humans
Metrics: AUROC; TPR and FPR at the 1 % / 5 % calibrated thresholds; expected calibration
error (ECE, 10 equal-width bins of P(AI)); window counts.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .paths import CALIBRATION, REPORTS
from .train import DETECTORS, group_bootstrap

MODELS = ["classical_tfidf", "lm_features_gpt2", "modernbert", "fused"]
LABEL = {"classical_tfidf": "TF-IDF (cheap stage)", "lm_features_gpt2": "GPT-2 LM features",
         "modernbert": "ModernBERT", "fused": "Fused"}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def prob(df: pd.DataFrame, model: str) -> np.ndarray:
    return df["fused"].values if model == "fused" else df[f"{model}_prob"].values


def score(df: pd.DataFrame, model: str) -> np.ndarray:
    """P(AI) — the scale every threshold in calibration.json is expressed on."""
    return prob(df, model)


def thresholds(cal: dict) -> dict[str, dict[float, float]]:
    th = {d: {o["target_fpr"]: o["threshold"] for o in cal["detectors"][d]["operating_points"]}
          for d in DETECTORS}
    th["fused"] = {o["target_fpr"]: o["threshold"] for o in cal["operating_points"]}
    return th


def metrics(df: pd.DataFrame, model: str, th: dict) -> dict:
    y, s = df.label.values, score(df, model)
    ok = ~np.isnan(s)   # extra human windows (test_x) carry ModernBERT / fused scores only
    y, s, df = y[ok], s[ok], df[ok]
    r = {"n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum())}
    if len(df) == 0:
        return r | {"auroc": None, "ece": None}
    r["auroc"] = float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else None
    for t, thr in th[model].items():
        flag = s >= thr
        r[f"tpr@{t:g}"] = float(flag[y == 1].mean()) if r["n_ai"] else None
        r[f"fpr@{t:g}"] = float(flag[y == 0].mean()) if r["n_human"] else None
    r["ece"] = ece(y, prob(df, model)) if r["n_human"] and r["n_ai"] else None
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="2026.12.0")
    a = ap.parse_args()
    out = CALIBRATION / a.version
    cal = json.loads((out / "calibration.json").read_text())
    sc = pd.read_parquet(out / "scores.parquet")
    th = thresholds(cal)

    clean = sc.attack == "none"
    ind = sc[(sc.split == "test") & sc.academic & clean]
    ind_h = ind[ind.label == 0]
    sets = {
        "in_domain": ind,
        "in_domain_full": ind[ind.n_words == 400],
        "in_domain_short": ind[ind.n_words < 400],
        "unseen_domain": sc[sc.split == "unseen_domain"],
        "unseen_domain_academic": sc[(sc.split == "unseen_domain") & sc.academic],
        "unseen_gen": pd.concat([sc[sc.split == "unseen_gen"], ind_h]),
        # closest to the product: full 400-word academic windows, unseen generators
        "unseen_gen_full": pd.concat([sc[(sc.split == "unseen_gen") & sc.academic],
                                      ind_h]).query("n_words == 400"),
        "adversarial": pd.concat([sc[sc.split == "adversarial"], ind_h]),
        # 2026.12.3: held-out half of the extra DetectRL-X human windows (pipeline.broad_human;
        # news, novel, SEO, webtext, wiki); human only, so FPR only
        "new_genres_heldout": sc[sc.split == "test_x"],
    }
    # registers and lengths (2026.12.0): informal text, held-out generator, short windows
    inf = sc[(sc.split == "test") & (sc.register == "informal") & clean]
    tgt = sc[(sc.split == "test") & sc.register.isin(["academic", "informal"]) & clean]
    tgt_h = tgt[tgt.label == 0]
    grok = sc[(sc.split == "unseen_gen") & (sc.generator == "grok-4.3")]
    sets |= {
        "informal": inf,
        "academic_and_informal": tgt,
        "grok_academic": pd.concat([grok[grok.register == "academic"], ind_h]),
        "grok_informal": pd.concat([grok[grok.register == "informal"], inf[inf.label == 0]]),
    }
    for lo, hi in ((40, 100), (101, 200), (201, 300), (301, 399), (400, 400)):
        def band(d, lo=lo, hi=hi):
            return d[(d.n_words >= lo) & (d.n_words <= hi)]
        sets[f"len_{lo}-{hi}"] = band(tgt)
        sets[f"len_{lo}-{hi}_informal"] = band(inf)
        sets[f"len_{lo}-{hi}_grok"] = pd.concat([band(grok), band(tgt_h)])
    res: dict = {"sets": {}, "by_generator": {}, "by_attack": {}, "human_fpr_by_domain": {},
                 "disagreement": {}, "cascade": {}, "length": {}}
    for name, d in sets.items():
        res["sets"][name] = {m: metrics(d, m, th) for m in MODELS}

    # per generator TPR (unseen + in-domain test AI), at calibrated thresholds
    ai = sc[(sc.label == 1) & sc.split.isin(["test", "unseen_gen"]) & clean]
    for (src, gen), g in ai.groupby(["source", "generator"]):
        res["by_generator"][f"{src}:{gen}"] = {
            "n_ai": len(g), "split": g.split.iloc[0],
            **{f"{m}_tpr@{t:g}": float((score(g, m) >= th[m][t]).mean())
               for m in MODELS for t in th[m]}}

    full = ai[ai.n_words == 400]
    res["by_generator_full"] = {
        f"{src}:{gen}": {"n_ai": len(g), "n_docs": int(g.doc_id.nunique()),
                         "split": g.split.iloc[0],
                         **{f"{m}_tpr@{t:g}": float((score(g, m) >= th[m][t]).mean())
                            for m in MODELS for t in th[m]}}
        for (src, gen), g in full.groupby(["source", "generator"])}

    # per attack, AI windows and human windows separately
    adv = sc[sc.split == "adversarial"]
    for (src, att, lab), g in adv.groupby(["source", "attack", "label"]):
        key = f"{src}:{att}:{'ai' if lab else 'human'}"
        res["by_attack"][key] = {"n": len(g), **{
            f"{m}_flag@{t:g}": float((score(g, m) >= th[m][t]).mean())
            for m in MODELS for t in th[m]}}

    # human false-positive rate per domain (academic + others), test-side splits only
    hum = sc[(sc.label == 0) & sc.split.isin(["test", "unseen_domain", "test_x"]) & clean]
    for dom, g in hum.groupby("domain"):
        b = {f"{m}_fpr@{t:g}": (float((score(g, m) >= th[m][t])[~np.isnan(score(g, m))].mean())
                                if (~np.isnan(score(g, m))).any() else None)
             for m in ("classical_tfidf", "fused") for t in th[m]}
        bs = group_bootstrap(g, (score(g, "fused") >= th["fused"][0.05]).astype(int), n=500)
        res["human_fpr_by_domain"][dom] = {
            "n": len(g), "n_docs": int(g.doc_id.nunique()), "split": g.split.iloc[0], **b,
            "fused_fpr@0.05_ci95": [1 - bs["specificity_ci95"][1], 1 - bs["specificity_ci95"][0]]}

    # cheap vs expensive disagreement (in-domain test) — drives prediction-powered inference
    d = ind
    cheap = d["classical_tfidf"].values  # logits for correlations
    for exp in ("lm_features_gpt2", "modernbert", "fused"):
        e = d[exp].values if exp != "fused" else np.log(d.fused / (1 - d.fused + 1e-12) + 1e-12)
        fc = score(d, "classical_tfidf") >= th["classical_tfidf"][0.05]
        fe = score(d, exp) >= th[exp][0.05]
        po = (fc == fe).mean()
        pe = fc.mean() * fe.mean() + (1 - fc.mean()) * (1 - fe.mean())
        res["disagreement"][exp] = {
            "pearson_logit": float(np.corrcoef(cheap, e)[0, 1]),
            "spearman_logit": float(pd.Series(cheap).corr(pd.Series(e), method="spearman")),
            "flag_agreement@0.05": float(po), "cohen_kappa@0.05": float((po - pe) / (1 - pe)),
            "flag_disagreement_rate@0.05": float(1 - po),
            "flag_corr@0.05": float(np.corrcoef(fc, fe)[0, 1]),
            "n": len(d)}
    for exp in ("fused",):
        for nm, dd in (("in_domain", ind), ("unseen_gen", sets["unseen_gen"])):
            fc = score(dd, "classical_tfidf") >= th["classical_tfidf"][0.05]
            fe = score(dd, exp) >= th[exp][0.05]
            res["disagreement"][f"{exp}_flag_corr_{nm}"] = float(np.corrcoef(fc, fe)[0, 1])

    # cascade: cheap decides outside its band, fused decides inside
    c = cal.get("cascade_tfidf")   # 2026.12.3 has no cascade (ModernBERT runs everywhere)
    lo, hi = (c["low"], c["high"]) if c else (0.0, 0.0)
    for nm, dd in ((("in_domain", ind), ("unseen_gen", sets["unseen_gen"]),
                    ("adversarial", sets["adversarial"])) if c else ()):
        s = dd["classical_tfidf_prob"].values
        band = (s >= lo) & (s < hi)
        for t in th["fused"]:
            flag = np.where(band, dd.fused.values >= th["fused"][t],
                            s >= hi)
            y = dd.label.values
            res["cascade"][f"{nm}@{t:g}"] = {
                "expensive_fraction": float(band.mean()),
                "tpr": float(flag[y == 1].mean()), "fpr": float(flag[y == 0].mean()),
                "fused_only_tpr": float((dd.fused.values >= th["fused"][t])[y == 1].mean()),
                "fused_only_fpr": float((dd.fused.values >= th["fused"][t])[y == 0].mean()),
                "n": len(dd)}

    (REPORTS / f"eval_{a.version}.json").write_text(json.dumps(res, indent=2))
    cal["eval"] = {
        "test_sets": {k: {m: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                              for kk, vv in v.items()} for m, v in res["sets"][k].items()}
                      for k in ("in_domain", "in_domain_full", "unseen_domain", "unseen_gen",
                                "adversarial", "informal", "academic_and_informal",
                                "grok_academic", "grok_informal")},
        "report": f"research/data/reports/eval_{a.version}.json",
        "doc": "docs/research-data_calibration.md",
    }
    (out / "calibration.json").write_text(json.dumps(cal, indent=2))
    write_md(res, a.version)
    print(f"[evaluate] wrote reports/eval_{a.version}.json and .md")


def _f(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def write_md(res: dict, version: str) -> None:
    L = [f"<!-- generated by pipeline.evaluate for {version} -->"]
    L.append("\n### Detection metrics per test set\n")
    L.append("| Test set | Model | n human | n AI | AUROC | TPR @1% thr | FPR @1% thr | "
             "TPR @5% thr | FPR @5% thr | ECE |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for s, mm in res["sets"].items():
        for m, r in mm.items():
            L.append(f"| {s} | {LABEL[m]} | {r['n_human']} | {r['n_ai']} | "
                     f"{_f(r['auroc'], False)} | {_f(r.get('tpr@0.01'))} | "
                     f"{_f(r.get('fpr@0.01'))} | {_f(r.get('tpr@0.05'))} | "
                     f"{_f(r.get('fpr@0.05'))} | {_f(r['ece'], False)} |")
    L.append("\n### Human false-positive rate by domain (calibrated thresholds)\n")
    L.append("| Domain | split | windows | docs | TF-IDF FPR @5% thr | Fused FPR @1% thr | "
             "Fused FPR @5% thr (95% CI) |")
    L.append("|---|---|---|---|---|---|---|")
    for dom, r in sorted(res["human_fpr_by_domain"].items()):
        ci = r["fused_fpr@0.05_ci95"]
        L.append(f"| {dom} | {r['split']} | {r['n']} | {r['n_docs']} | "
                 f"{_f(r['classical_tfidf_fpr@0.05'])} | {_f(r['fused_fpr@0.01'])} | "
                 f"{_f(r['fused_fpr@0.05'])} ({_f(ci[0])}–{_f(ci[1])}) |")
    L.append("\n### TPR by generator (AI windows, calibrated thresholds)\n")
    L.append("| Source:generator | split | n AI | TF-IDF @5% | GPT-2 @5% | ModernBERT @5% | "
             "Fused @1% | Fused @5% |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g, r in sorted(res["by_generator"].items()):
        L.append(f"| {g} | {r['split']} | {r['n_ai']} | {_f(r['classical_tfidf_tpr@0.05'])} | "
                 f"{_f(r['lm_features_gpt2_tpr@0.05'])} | {_f(r['modernbert_tpr@0.05'])} | "
                 f"{_f(r['fused_tpr@0.01'])} | {_f(r['fused_tpr@0.05'])} |")
    L.append("\n### Flag rate by attack (share of windows flagged AI)\n")
    L.append("| Source:attack:class | n | TF-IDF @5% | GPT-2 @5% | ModernBERT @5% | Fused @1% | "
             "Fused @5% |")
    L.append("|---|---|---|---|---|---|---|")
    for k, r in sorted(res["by_attack"].items()):
        L.append(f"| {k} | {r['n']} | {_f(r['classical_tfidf_flag@0.05'])} | "
                 f"{_f(r['lm_features_gpt2_flag@0.05'])} | {_f(r['modernbert_flag@0.05'])} | "
                 f"{_f(r['fused_flag@0.01'])} | {_f(r['fused_flag@0.05'])} |")
    L.append("\n### Cheap vs expensive disagreement (in-domain test)\n")
    L.append("| Expensive | Pearson (logits) | Spearman | flag agreement @5% | Cohen κ | "
             "flag corr |")
    L.append("|---|---|---|---|---|---|")
    for k, r in res["disagreement"].items():
        if isinstance(r, dict):
            L.append(f"| {LABEL[k]} | {r['pearson_logit']:.3f} | {r['spearman_logit']:.3f} | "
                     f"{_f(r['flag_agreement@0.05'])} | {r['cohen_kappa@0.05']:.3f} | "
                     f"{r['flag_corr@0.05']:.3f} |")
    L.append("\n### Cascade (cheap stage decides outside its band)\n")
    L.append("| Set @ target FPR | share sent to expensive | cascade TPR | cascade FPR | "
             "fused-only TPR | fused-only FPR |")
    L.append("|---|---|---|---|---|---|")
    for k, r in res["cascade"].items():
        L.append(f"| {k} | {_f(r['expensive_fraction'])} | {_f(r['tpr'])} | {_f(r['fpr'])} | "
                 f"{_f(r['fused_only_tpr'])} | {_f(r['fused_only_fpr'])} |")
    (REPORTS / f"eval_{version}.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
