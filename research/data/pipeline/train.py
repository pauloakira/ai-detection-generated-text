"""Step 3: fit detectors + fusion, choose thresholds on human calibration windows, write
calibration.json and the joblib artifact.

    python -m pipeline.train [--version 2026.12.0]

Fitting uses split == "train" only. Fusion is fitted on out-of-fold detector scores
(GroupKFold by group_id) so it never sees a detector's score on its own training text.
Thresholds use split == "calib" human academic windows only. Sensitivity / specificity at
each operating point are measured on split == "test" (academic, no attack) with
group-bootstrap 95% CIs (windows of one document are not independent).

Every window's detector scores are written to <SSD>/calibration/<version>/scores.parquet for
pipeline.evaluate.
"""
from __future__ import annotations

import argparse
import hashlib
import datetime as dt
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import features as F
from .paths import CALIBRATION, DATASETS, MANIFESTS, SSD, WINDOWS
from .textnorm import MAX_TOKENS, OVERLAP_WORDS, WINDOW_WORDS

SEED = 13
TARGET_FPRS = (0.01, 0.05)
# names match the backend detectors (backend/app/infrastructure/detectors/*.py)
GPT2_FEATURES = ["log_likelihood", "log_rank", "entropy", "fastdetect_crit"]
MB_FEATURES = ["logit"]
DETECTORS = ["lm_features_gpt2", "modernbert", "classical_tfidf"]
# window length in words (a window shorter than 40 words uses the first band)
LENGTH_BANDS = [(0, 100), (101, 200), (201, 300), (301, 400)]


def tfidf_pipeline(C: float = 4.0) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3,
                                  max_features=300_000, sublinear_tf=True, dtype=np.float32)),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=3000)),
    ])


def dense_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))])


# the fine-tune that scored pipeline.broad_human's file before it recorded a hash (2026.12.3)
XH_LEGACY_SHA = "82ccbfc2"


def extra_human_logits(x: pd.DataFrame, mb_sha: str, feats: pd.DataFrame | None) -> np.ndarray:
    """ModernBERT logits of the extra human windows for the model being calibrated. The logits
    stored in the file belong to one model only; for any other model they must come from that
    model's own features (features_modal --extra-human). Never mixes two models' scores."""
    stored = set(x.mb_sha256) if "mb_sha256" in x else {XH_LEGACY_SHA}
    if mb_sha and len(stored) == 1 and mb_sha.startswith(next(iter(stored)) or "?"):
        return x.logit.values
    lg = (pd.Series(dtype=float) if feats is None else
          feats.drop_duplicates("win_id").set_index("win_id").logit_1_minus_0)
    out = x.win_id.map(lg)
    if out.isna().any():
        raise SystemExit(f"[train] {int(out.isna().sum())} extra human windows have no score from "
                         "this model (the stored logits are another model's): run "
                         "pipeline.features_modal --extra-human, or drop --extra-human")
    return out.values


def load_table(mb: str = "modernbert", ft_dir: str = "",
               windows_file: str = "windows.parquet") -> pd.DataFrame:
    win = pd.read_parquet(WINDOWS / windows_file)
    g = F.load("gpt2")
    m = F.load(mb)
    g["log_likelihood"] = -g["log_ppl"]          # mean token log-likelihood
    m = m.rename(columns={"logit_1_minus_0": "logit"})  # = log(p_ai / (1 - p_ai)), class 1 = AI
    df = win.merge(g, on="win_id", how="inner").merge(m, on="win_id", how="inner")
    from .extract import MAGE_INFORMAL
    informal = df.domain.str.startswith("informal:") | df.domain.isin(
        [f"mage:{g}" for g in MAGE_INFORMAL])
    df["register"] = np.where(df.academic, "academic", np.where(informal, "informal", "other"))
    # windows the fine-tuned ModernBERT was trained on: its scores there are memorised, so
    # neither its logistic map nor the fusion may be fitted on them
    from .lang import is_english
    df["english"] = df.text.map(is_english)
    df["ft_seen"] = False
    if mb != "modernbert":
        ft_dir = ft_dir or ("finetune2" if mb == "modernbert_ft2" else "finetune")
        roles = pd.read_parquet(DATASETS / ft_dir / "ft_roles.parquet")
        df["ft_seen"] = df.win_id.isin(roles.win_id[roles.role == "ft"])
    missing = len(win) - len(df)
    if missing:
        print(f"[train] WARNING {missing} windows lack cached features and are skipped")
    return df.reset_index(drop=True)


def fit_modernbert(tr: pd.DataFrame) -> Pipeline:
    mb = tr[~tr.ft_seen]
    return dense_pipeline().fit(mb[MB_FEATURES].values, mb.label.values)


def fit_detectors(tr: pd.DataFrame) -> dict[str, Pipeline]:
    models = {
        "lm_features_gpt2": dense_pipeline().fit(tr[GPT2_FEATURES].values, tr.label.values),
        "modernbert": fit_modernbert(tr),
        "classical_tfidf": tfidf_pipeline().fit(tr.text.values, tr.label.values),
    }
    return models


def detector_logits(models: dict[str, Pipeline], df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "lm_features_gpt2": models["lm_features_gpt2"].decision_function(df[GPT2_FEATURES].values),
        "modernbert": models["modernbert"].decision_function(df[MB_FEATURES].values),
        "classical_tfidf": models["classical_tfidf"].decision_function(df.text.values),
    }, index=df.index)


def threshold_at_fpr(human_scores: np.ndarray, fpr: float) -> float:
    """Smallest threshold t (score >= t flags AI) with empirical FPR <= fpr."""
    s = np.sort(human_scores)
    k = int(np.floor(fpr * len(s)))  # number of humans allowed at/above t
    if k == 0:
        return float(np.nextafter(s[-1], np.inf))
    return float(np.nextafter(s[len(s) - k - 1], np.inf))


def group_bootstrap(df: pd.DataFrame, flag: np.ndarray, n: int = 1000) -> dict:
    """Sensitivity/specificity with 95% CIs, resampling documents (group_id)."""
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"g": df.group_id.values, "y": df.label.values, "f": flag})
    agg = d.groupby(["g", "y"]).f.agg(["sum", "count"]).unstack(fill_value=0)
    agg = agg.reindex(columns=pd.MultiIndex.from_product([["sum", "count"], [0, 1]]),
                      fill_value=0)
    pos_s, pos_n = agg[("sum", 1)].values, agg[("count", 1)].values
    neg_s, neg_n = agg[("sum", 0)].values, agg[("count", 0)].values
    sens = pos_s.sum() / max(pos_n.sum(), 1)
    spec = 1 - neg_s.sum() / max(neg_n.sum(), 1)
    G = len(agg)
    bs_sens, bs_spec = [], []
    for _ in range(n):
        i = rng.integers(0, G, G)
        bs_sens.append(pos_s[i].sum() / max(pos_n[i].sum(), 1))
        bs_spec.append(1 - neg_s[i].sum() / max(neg_n[i].sum(), 1))
    ci = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]  # noqa: E731
    return {"sensitivity": float(sens), "specificity": float(spec),
            "sensitivity_ci95": ci(bs_sens), "specificity_ci95": ci(bs_spec),
            "n_ai": int(pos_n.sum()), "n_human": int(neg_n.sum()),
            "n_ai_docs": int((pos_n > 0).sum()), "n_human_docs": int((neg_n > 0).sum())}


def ood_role(group_id: str) -> str:
    u = int(hashlib.sha1(f"ood:{group_id}".encode()).hexdigest()[:12], 16) / 16**12
    return "calib" if u < 0.5 else "test"


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="2026.12.0")
    ap.add_argument("--ood-calib", action="store_true",
                    help="also hold thresholds on half of the unseen-domain human documents "
                         "(moved to split=calib_ood; the other half stays for evaluation)")
    ap.add_argument("--mb", default="modernbert", choices=["modernbert", "modernbert_ft", "modernbert_ft2",
                             "modernbert_large", "modernbert_large_plain"],
                    help="ModernBERT feature set: published checkpoint or our fine-tune")
    ap.add_argument("--fusion-detectors", default=",".join(DETECTORS),
                    help="detectors the fused verdict uses (2026.12.3: modernbert); the others "
                         "keep their own calibration entries for display, outside the fusion")
    ap.add_argument("--extra-human", action="store_true",
                    help="add pipeline.broad_human windows: role 'calib' joins threshold choice "
                         "as pool 'new_genres', role 'test' is kept for evaluation (split test_x)")
    ap.add_argument("--threshold-scope", default="all", choices=["all", "academic"],
                    help="academic: thresholds and test operating points use academic human "
                         "windows only (calib academic + calib_ood academic); informal, "
                         "webtext, SEO, news, novel and wiki are left out of threshold choice")
    ap.add_argument("--english-train", action="store_true",
                    help="fit only on English train windows (pipeline/lang.py), without human "
                         "windows dated 2022 or later")
    ap.add_argument("--windows-file", default="windows.parquet",
                    help="window table under datasets/windows (windows_2026.12.4.parquet = the "
                         "table the live calibration was fitted on)")
    ap.add_argument("--ft-dir", default="",
                    help="folder under DATASETS with the fine-tune's ft_roles.parquet (default: "
                         "finetune2 for modernbert_ft2, else finetune)")
    ap.add_argument("--display-from", default="",
                    help="staged version whose GPT-2 and TF-IDF entries are copied instead of "
                         "refitted (they are outside a ModernBERT-only fusion); fits only the "
                         "one-feature ModernBERT map, so it takes seconds")
    ap.add_argument("--no-cascade", action="store_true",
                    help="omit the TF-IDF cascade band (it would skip the fused detector)")
    a = ap.parse_args()
    fdets = a.fusion_detectors.split(",")
    assert set(fdets) <= set(DETECTORS) and fdets, fdets
    if a.display_from and (fdets != ["modernbert"] or not a.no_cascade):
        raise SystemExit("--display-from needs --fusion-detectors modernbert --no-cascade")
    fitted = ["modernbert"] if a.display_from else DETECTORS
    out = CALIBRATION / a.version
    out.mkdir(parents=True, exist_ok=True)

    df = load_table(a.mb, a.ft_dir, a.windows_file)
    tr = df[df.split == "train"]
    if a.english_train:   # second fine-tune's rules: English only, no human text dated 2022+
        tr = tr[tr.english & ~((tr.label == 0) & (tr.year >= 2022))]
    print(f"[train] train windows: {len(tr)} ({tr.label.mean():.2f} AI)", flush=True)

    # ---- out-of-fold detector scores for the fusion -------------------------------------
    oof = pd.DataFrame(index=tr.index, columns=DETECTORS, dtype=float)
    # (all detectors are still fitted: the ones outside the fusion keep display calibrations)
    for k, (i, j) in enumerate(GroupKFold(n_splits=5).split(tr, tr.label, tr.group_id)):
        if a.display_from:
            oof.loc[tr.index[j], "modernbert"] = fit_modernbert(tr.iloc[i]).decision_function(
                tr.iloc[j][MB_FEATURES].values)
        else:
            m = fit_detectors(tr.iloc[i])
            oof.iloc[j] = detector_logits(m, tr.iloc[j]).values
        print(f"[train] fold {k}: " + ", ".join(
            f"{d} AUROC {roc_auc_score(tr.label.iloc[j], oof.iloc[j][d].astype(float)):.3f}" for d in fitted),
            flush=True)
    # fusion over per-detector probabilities (the backend's FusionCalibration contract)
    fusion = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    fz = ~tr.ft_seen.values
    print(f"[train] fusion rows: {fz.sum()} (excluded {(~fz).sum()} fine-tune windows)")
    fusion.fit(sigmoid(oof[fdets].values[fz].astype(float)), tr.label.values[fz])

    # ---- final detectors on all training windows ----------------------------------------
    if a.display_from:
        models = {"modernbert": fit_modernbert(tr)}
        prev = pd.read_parquet(CALIBRATION / a.display_from / "scores.parquet",
                               columns=["win_id", "lm_features_gpt2", "classical_tfidf"])
        scores = df[["win_id"]].merge(prev.drop_duplicates("win_id"), on="win_id", how="left")
        assert len(scores) == len(df) and scores.notna().all().all(), "windows without old scores"
        scores = scores.drop(columns="win_id").set_index(df.index)
        scores["modernbert"] = models["modernbert"].decision_function(df[MB_FEATURES].values)
    else:
        models = fit_detectors(tr)
        scores = detector_logits(models, df)
    for d in DETECTORS:
        scores[f"{d}_prob"] = sigmoid(scores[d])
    scores["fused"] = sigmoid(fusion.decision_function(
        scores[[f"{d}_prob" for d in fdets]].values))
    meta_cols = ["win_id", "doc_id", "source", "domain", "academic", "register", "label",
                 "generator", "attack", "group_id", "split", "n_words", "english"]
    sc = pd.concat([df[meta_cols], scores], axis=1)
    if a.extra_human:
        if fdets != ["modernbert"]:
            raise SystemExit("--extra-human windows carry only ModernBERT scores: needs "
                             "--fusion-detectors modernbert")
        from .broad_human import OUT as XH
        from .lang import is_english
        x = pd.read_parquet(XH)
        sha = "" if a.mb == "modernbert" else hashlib.sha256(
            (F.ft_model_dir() / "model.safetensors").read_bytes()).hexdigest()
        x["logit"] = extra_human_logits(x, sha, F.load(a.mb))
        xs = pd.DataFrame({"modernbert": models["modernbert"].decision_function(
            x[MB_FEATURES].values)})
        xs["modernbert_prob"] = sigmoid(xs.modernbert)
        xs["fused"] = sigmoid(fusion.decision_function(xs[["modernbert_prob"]].values))
        xm = pd.DataFrame({"win_id": x.win_id, "doc_id": x.doc_id, "source": x.source,
                           "domain": x.domain, "academic": False, "register": "other",
                           "label": 0, "generator": "human", "attack": "none",
                           "group_id": x.group_id,
                           "english": x.text.map(is_english) if "text" in x else True,
                           "split": np.where(x.role == "calib", "calib_x", "test_x"),
                           "n_words": x.n_words})
        sc = pd.concat([sc, pd.concat([xm, xs], axis=1)], ignore_index=True)
        print(f"[train] extra human windows: {xm.split.value_counts().to_dict()}", flush=True)
    if a.ood_calib:
        # unfamiliar human text for threshold choice: half of the unseen-domain human
        # documents (by group hash) move to calib_ood, so no evaluation set contains them
        ood = ((sc.split == "unseen_domain") & (sc.label == 0) & (sc.attack == "none") &
               (sc.group_id.map(ood_role) == "calib"))
        sc.loc[ood, "split"] = "calib_ood"
        print(f"[train] calib_ood human windows: {int(ood.sum())} "
              f"({sc[ood].domain.nunique()} domains)", flush=True)
    sc.to_parquet(out / "scores.parquet", index=False)

    # ---- thresholds on human calibration windows ----------------------------------------
    acad = a.threshold_scope == "academic"
    target = sc.register.isin(["academic"] if acad else ["academic", "informal"]) & \
        (sc.attack == "none")
    if acad:   # English only: drop windows whose text is not English (some theses.fr are French)
        target &= sc.english
        print(f"[train] non-English academic windows left out of thresholds and test: "
              f"{int((sc.register.eq('academic') & ~sc.english).sum())}", flush=True)
    ood_splits = ["calib_ood"] if acad else ["calib_ood", "calib_x"]
    cal_h = sc[((sc.split == "calib") & (sc.label == 0) & target) |
               (sc.split.isin(ood_splits) & (sc.label == 0) &
                ((sc.register == "academic") & sc.english if acad else True))].copy()
    # threshold pools: each must hold the target FPR; the stricter threshold wins
    cal_h["pool"] = np.select([cal_h.split == "calib_ood", cal_h.split == "calib_x"],
                              ["unfamiliar", "new_genres"],
                              # academic scope: one pool per academic source (abstracts, SciGen,
                              # pes2o papers, theses), so no source's humans dominate the cut
                              "academic:" + cal_h.source if acad else cal_h.register)
    test = sc[(sc.split == "test") & target]
    print(f"[train] calib human windows: {cal_h.pool.value_counts().to_dict()}; "
          f"test windows: {len(test)}", flush=True)

    def ops(col: str) -> list[dict]:
        # the threshold must hold the target FPR in *each* register: take the stricter one
        res = []
        ch = cal_h.dropna(subset=[col])  # extra windows: ModernBERT / fused scores only
        for t in TARGET_FPRS:
            per = {r: threshold_at_fpr(g[col].values, t) for r, g in ch.groupby("pool")}
            thr = max(per.values())
            m = group_bootstrap(test, (test[col].values >= thr).astype(int))
            res.append({"target_fpr": t, "threshold": thr,
                        "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                        "n_human": m["n_human"], "n_ai": m["n_ai"],
                        "sensitivity_ci95": m["sensitivity_ci95"],
                        "specificity_ci95": m["specificity_ci95"],
                        "n_human_docs": m["n_human_docs"], "n_ai_docs": m["n_ai_docs"],
                        "calib_fpr": float((ch[col].values >= thr).mean()),
                        "calib_fpr_by_pool": {r: float((g[col].values >= thr).mean())
                                                  for r, g in ch.groupby("pool")},
                        "n_calib_human": int(len(ch))})
        return res

    fused_ops = ops("fused")
    # thresholds on P(AI); extra windows have no GPT-2 / TF-IDF score, so those detectors'
    # display thresholds use the pools they were scored on
    det_ops = {d: ops(f"{d}_prob") for d in DETECTORS}

    # ---- fused operating points per window-length band (additive contract field) -------
    def band_ops() -> list[dict]:
        res = []
        for lo, hi in LENGTH_BANDS:
            inb = lambda d: d[(d.n_words >= lo) & (d.n_words <= hi)]  # noqa: E731
            ch, te = inb(cal_h), inb(test)
            pts = []
            for t in TARGET_FPRS:
                per = {r: threshold_at_fpr(g.fused.values, t) for r, g in ch.groupby("pool")}
                # a band may only be stricter than the global threshold: in-distribution calib
                # humans score near 0 on long windows, so a looser band threshold does not hold
                # its FPR on out-of-distribution human text
                glob = next(o["threshold"] for o in fused_ops if o["target_fpr"] == t)
                band_thr = max(per.values())
                thr = max(band_thr, glob)
                m = group_bootstrap(te, (te.fused.values >= thr).astype(int), n=300)
                pts.append({"target_fpr": t, "threshold": thr, "band_calib_threshold": band_thr,
                            "sensitivity": m["sensitivity"], "specificity": m["specificity"],
                            "sensitivity_ci95": m["sensitivity_ci95"],
                            "specificity_ci95": m["specificity_ci95"],
                            "n_human": m["n_human"], "n_ai": m["n_ai"],
                            "calib_fpr_by_pool": {r: float((g.fused.values >= thr).mean())
                                                      for r, g in ch.groupby("pool")},
                            "n_calib_human_by_pool": ch.pool.value_counts().to_dict()})
            res.append({"min_words": lo, "max_words": hi, "operating_points": pts})
        return res

    # ---- cascade band for the cheap stage -----------------------------------------------
    cal_ai = sc[(sc.split == "calib") & (sc.label == 1) & target]
    cheap = "classical_tfidf_prob"
    cascade = {
        "detector": "classical_tfidf", "score": "probability",
        "low": float(np.quantile(cal_ai[cheap], 0.01)),
        "high": threshold_at_fpr(cal_h[cheap].values, 0.005),
        "rule": "run the expensive detectors only when low <= P_tfidf(AI) < high; below low "
                "the window is human, at/above high it is AI, without the expensive stage. "
                "<= 1% of calib AI windows fall below low; <= 0.5% of calib human windows "
                "reach high.",
    }

    # ---- artifacts ----------------------------------------------------------------------
    if a.display_from:
        src = CALIBRATION / a.display_from
        shutil.copy(src / "classical_tfidf.joblib", out / "classical_tfidf.joblib")
        kept = json.loads((src / "calibration.json").read_text())["detectors"]
    else:
        joblib.dump(models["classical_tfidf"], out / "classical_tfidf.joblib", compress=3)

    def dense_params(p: Pipeline, feats: list[str]) -> dict:
        s, c = p.named_steps["scaler"], p.named_steps["clf"]
        return {"features": feats, "scaler": {"mean": s.mean_.tolist(), "std": s.scale_.tolist()},
                "coef": c.coef_[0].tolist(), "intercept": float(c.intercept_[0])}

    from huggingface_hub import scan_cache_dir  # noqa: F401  (revision lookup below)

    def rev(repo: str) -> str:
        from .paths import HF_CACHE
        refs = HF_CACHE / "hub" / f"models--{repo.replace('/', '--')}" / "refs" / "main"
        return refs.read_text().strip() if refs.exists() else ""

    def base_of(d, rev) -> dict:
        """Starting checkpoint of a fine-tune, from its train_log.json."""
        p = d / "train_log.json"
        log = json.loads(p.read_text()) if p.exists() else {}
        base = log.get("base", F.MODERNBERT)
        return {"base_model": base, "base_revision": log.get("base_revision") or rev(base)}

    summary = json.loads((MANIFESTS / "windows_summary.json").read_text())
    if a.mb == "modernbert":
        mb_source = {"model": F.MODERNBERT, "revision": rev(F.MODERNBERT)}
    else:
        d = F.ft_model_dir()
        w = d / "model.safetensors"
        mb_source = {
            # path relative to the data root (the backend's MODELS_DIR); not a Hub id
            "model": str(d.relative_to(SSD)), "revision": "",
            "model_sha256": hashlib.sha256(w.read_bytes()).hexdigest(),
            **base_of(d, rev),
        }
    calib = {
        "version": a.version,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "window": {"words": WINDOW_WORDS, "overlap": OVERLAP_WORDS, "max_tokens": MAX_TOKENS,
                   "normalisation": "research/data/pipeline/textnorm.py (NFKC, invisible-char "
                                    "removal, per-word homoglyph folding, whitespace collapse)"},
        "detectors": {
            "lm_features_gpt2": kept["lm_features_gpt2"] if a.display_from else {
                "model": F.GPT2, "revision": rev(F.GPT2),
                **dense_params(models["lm_features_gpt2"], GPT2_FEATURES),
                "output": "P(AI) = sigmoid(intercept + coef . ((x - mean) / std))",
                "feature_definitions": "pipeline/features.py docstring; ids truncated to "
                                       "max_tokens, no BOS; log_likelihood = mean token "
                                       "log-likelihood",
                "operating_points": det_ops["lm_features_gpt2"],
            },
            "modernbert": {
                **mb_source,
                **dense_params(models["modernbert"], MB_FEATURES),
                "output": "P(AI) = sigmoid(intercept + coef . ((x - mean) / std))",
                "feature_definitions": "logit = classifier logits[1] - logits[0] "
                                       "(= log(p1 / (1 - p1)) of the softmax), "
                                       "tokenizer truncation max_length = max_tokens",
                "operating_points": det_ops["modernbert"],
            },
            "classical_tfidf": kept["classical_tfidf"] if a.display_from else {
                "joblib_path": "classical_tfidf.joblib",
                "sklearn_version": sklearn.__version__,
                "input": "normalised window text",
                "output": "P(AI) = pipeline.predict_proba([text])[0, 1] "
                          "(= sigmoid(decision_function))",
                "operating_points": det_ops["classical_tfidf"],
            },
        },
        "fusion": {
            "detectors": fdets,
            "coef": fusion.coef_[0].tolist(), "intercept": float(fusion.intercept_[0]),
            "output": "P(AI) = sigmoid(intercept + sum(coef[i] * P_i(AI)))",
            "fitted_on": "out-of-fold detector probabilities (5-fold GroupKFold), train split"
                         + ("" if a.mb == "modernbert" else
                            ", excluding the windows the fine-tuned ModernBERT was trained on"),
        },
        **({} if fdets == DETECTORS else {"detectors_outside_fusion": {
            d: "calibrated for display only; not part of the verdict"
            for d in DETECTORS if d not in fdets}}),
        "operating_points": fused_ops,
        **({"scope": "academic"} if acad else {}),
        "operating_points_measured_on": ("split=test, academic register only, no attack "
                                         "(windows); each threshold is the stricter of the ones "
                                         "giving the target FPR on split=calib human academic "
                                         "windows of each source (pools 'academic:<source>': "
                                         "RAID abstracts, MAGE SciGen, pes2o, theses.fr) and "
                                         "on held-aside unseen-domain academic "
                                         "human windows (split=calib_ood, pool 'unfamiliar'). "
                                         "Scope: English academic text (non-English windows "
                                         "left out by pipeline/lang.py). Informal, webtext, SEO, news, "
                                         "novel and wiki human text played no part in "
                                         "threshold choice") if acad else
                                        ("split=test, academic + informal registers, no attack "
                                        "(windows); each threshold is the stricter of the ones "
                                        "giving the target FPR on split=calib human academic "
                                        "windows and on calib human informal windows"
                                        + (" and on held-aside unseen-domain human windows "
                                           "(split=calib_ood, pool 'unfamiliar')"
                                           if a.ood_calib else "")
                                        + ("; and on extra unseen-genre human windows "
                                           "(pipeline.broad_human, DetectRL-X news, novel, "
                                           "SEO, webtext, wiki; split=calib_x, pool "
                                           "'new_genres')" if a.extra_human else "")),
        # Not "cascade": the backend compares cascade.low/high with its *heuristic* cheap score,
        # which would skip the expensive detectors on a meaningless number. Absent = run them
        # everywhere (fail-safe) until the backend's cheap score is P_tfidf.
        **({} if a.no_cascade else {"cascade_tfidf": cascade}),
        # Additive: fused thresholds per window length = max(global threshold, the
        # stricter-of-registers threshold on calib humans of that band). A reader that ignores
        # this field uses "operating_points" for every window, as before.
        "operating_points_by_length": {
            "length_measure": "words in the normalised window (n_words)",
            "bands": band_ops(),
        },
        **({"display_detectors_from": a.display_from} if a.display_from else {}),
        "data": {"windows_by_split_label": summary["by_split_label"],
                 "provenance": "research/data/manifests/provenance.json"},
        "eval": {},  # filled by pipeline.evaluate
    }
    (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    print(json.dumps(fused_ops, indent=1))
    print(f"[train] wrote {out}/calibration.json")


if __name__ == "__main__":
    main()
