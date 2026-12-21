"""Formatting audit: can surface format alone tell human from AI? (docs section 15.1)

    python -m pipeline.format_audit --out reports/format_audit

No model, no spend, CPU only. Each text is seen two ways:
    raw    the text as the source gives it
    model  what the detector sees: pipeline.textnorm.normalise (whitespace collapsed, NFKC,
           invisible characters removed, homoglyphs folded); our training windows are already so
A content-free logistic probe on surface features is fitted by grouped 5-fold cross-validation
within each set, and trained on our training set and tested on each benchmark (and back).
Only the choosing halves are read; the final-test halves are never loaded into the probe.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")     # cached benchmark files only, never a download

from .paths import DATASETS, SSD  # noqa: E402
from .textnorm import normalise  # noqa: E402

SEED = 15
FOLDS = 5
# features, grouped; "length" is kept apart because length is partly content
LENGTH = ["log_chars", "log_words"]
LINES = ["has_newline", "newlines_per_1k", "log_line_len_median", "short_last_line"]
SPACES = ["double_space_per_1k", "ws_run3_per_1k", "tab_per_1k", "edge_ws", "nbsp_per_1k"]
QUOTES = ["curly_quote_per_1k", "straight_dquote_per_1k", "latex_quote_per_1k",
          "curly_apos_per_1k", "straight_apos_per_1k"]
DASHES = ["em_dash_per_1k", "en_dash_per_1k", "double_hyphen_per_1k", "spaced_hyphen_per_1k"]
UNICODE = ["non_ascii_per_1k", "ellipsis_char_per_1k", "invisible_per_1k", "other_symbol_per_1k"]
CORE = LINES + SPACES + QUOTES + DASHES + UNICODE          # format without length
EXTRA = ["space_before_punct_per_1k", "latex_markup_per_1k"]   # secondary probe only
GROUPS = {"lines": LINES, "spaces": SPACES, "quotes": QUOTES, "dashes": DASHES,
          "unicode": UNICODE, "length": LENGTH}
PROBES = {"format": CORE, "format+length": CORE + LENGTH, "length": LENGTH,
          "format+length+extra": CORE + LENGTH + EXTRA}

# section 15.1 verdict thresholds, fixed before any result was read
EXPOSED, FLIP, CLEAR = 0.75, 0.40, 0.65

_INVIS = re.compile("[\u00ad\u180e\u200b-\u200f\u2060-\u2064\ufeff\u202a-\u202e\u2066-\u2069]")


def features(t: str) -> dict[str, float]:
    n = max(len(t), 1)
    k = 1000 / n
    lines = [x for x in t.split("\n")]
    ll = [len(x) for x in lines if x.strip()] or [0]
    c = t.count
    return {
        "log_chars": np.log1p(len(t)), "log_words": np.log1p(len(t.split())),
        "has_newline": float("\n" in t.strip()), "newlines_per_1k": c("\n") * k,
        "log_line_len_median": np.log1p(np.median(ll)),
        "short_last_line": float(len(ll) > 1 and ll[-1] < 0.5 * np.median(ll)),
        "double_space_per_1k": len(re.findall(r"(?<! ) {2}(?! )", t)) * k,
        "ws_run3_per_1k": len(re.findall(r"[ \t]{3,}", t)) * k, "tab_per_1k": c("\t") * k,
        "edge_ws": float(t != t.strip()), "nbsp_per_1k": (c("\u00a0") + c("\u202f")) * k,
        "curly_quote_per_1k": (c("\u201c") + c("\u201d")) * k,
        "straight_dquote_per_1k": c('"') * k, "latex_quote_per_1k": (c("``") + c("''")) * k,
        "curly_apos_per_1k": (c("\u2018") + c("\u2019")) * k, "straight_apos_per_1k": c("'") * k,
        "em_dash_per_1k": c("\u2014") * k, "en_dash_per_1k": c("\u2013") * k,
        "double_hyphen_per_1k": c("--") * k, "spaced_hyphen_per_1k": c(" - ") * k,
        "non_ascii_per_1k": sum(ord(ch) > 127 for ch in t) * k,
        "ellipsis_char_per_1k": c("\u2026") * k, "invisible_per_1k": len(_INVIS.findall(t)) * k,
        "other_symbol_per_1k": sum(ord(ch) > 127 and not ch.isalnum() and not ch.isspace()
                                   and ch not in "\u201c\u201d\u2018\u2019\u2014\u2013\u2026"
                                   for ch in t) * k,
        "space_before_punct_per_1k": len(re.findall(r" [,.;:!?)]", t)) * k,
        "latex_markup_per_1k": (c("$") + c("\\") + c("{") + c("}")) * k,
    }


def table(texts: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([features(t) for t in texts], index=texts.index)


# ------------------------------------------------------------------------------ data
def training_set(name: str) -> pd.DataFrame:
    """Fine-tuning windows (already normalised: the model view is the only view)."""
    d = pd.read_parquet(DATASETS / name / "ft_data.parquet")
    return pd.DataFrame({"text": d.text.values, "label": d.label.values,
                         "group": d.win_id.str.split("#").str[0].values,
                         "cls": np.where(d.label == 1, "ai", "human"),
                         "source": d.win_id.str.split(":").str[0].values})


def benchmarks() -> dict[str, pd.DataFrame]:
    """Academic domains, choosing half only (robust_split); the final half is dropped here."""
    from .bench import academic as A
    from .bench import detectrl_domain
    from .bench.data import load

    sp = pd.read_parquet(SSD / "bench" / "robust_split.parquet")
    out = {}
    for b, name in (("raid_slice", "raid"), ("detectrl", "detectrl")):
        keep = set(sp.text_sha1[(sp.bench == b) & (sp.part == "choose")])
        d = load(b, SSD / "bench_cache")
        if b == "detectrl":     # as pipeline.bench.academic.load_bench sets it
            dom = detectrl_domain.domains(SSD / "bench_cache").set_index("text_id").domain
            d["domain"] = d.text_id.map(dom).fillna("")
        d = d[d.domain.isin(A.ACADEMIC[b]) & d.text_sha1.isin(keep)]
        d = d.drop_duplicates("text_sha1").reset_index(drop=True)
        polished = d.attack.str.contains("polish")
        edited = d.attack != "none"
        cls = np.where(d.label == 1,
                       np.where(polished, "ai_polished", np.where(edited, "ai_edited", "ai")),
                       np.where(polished, "human_polished",
                                np.where(edited, "human_edited", "human")))
        out[name] = pd.DataFrame({"text": d.text.values, "label": d.label.values,
                                  "group": d.text_sha1.values, "cls": cls,
                                  "source": d.attack.values})
    return out


def choosing_texts() -> pd.DataFrame | None:
    """DetectRL's never-scored arXiv texts, choosing part (section 14.4), if the master file is
    on the SSD. texts_of removes newlines exactly as DetectRL writes its own files."""
    from .stage1 import part_of, texts_of

    p = SSD / "bench_cache" / "detectrl_master" / "arxiv_2800.json"
    if not p.exists():
        return None
    d = texts_of(json.loads(p.read_text()), set())
    d = d[d.id.map(part_of) == "dev"].reset_index(drop=True)
    human = d.kind.str.endswith("_human") | (d.kind == "abstract")
    polished = d.kind.str.startswith("paraphrase_polish")
    edited = ~d.kind.isin(["abstract", "direct_prompt"]) & ~d.kind.str.startswith("prompt_")
    cls = np.where(human, np.where(polished, "human_polished",
                                   np.where(edited, "human_edited", "human")),
                   np.where(polished, "ai_polished", np.where(edited, "ai_edited", "ai")))
    return pd.DataFrame({"text": d.text.values, "label": (~human).astype(int).values,
                         "group": d.id.astype(str).values, "cls": cls, "source": d.kind.values})


# ------------------------------------------------------------------------------ probes
def _model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def _usable(X: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if X[c].std() > 0]


def cv_auroc(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, cols: list[str]) -> float:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    cols = _usable(X, cols)
    if not cols:
        return 0.5
    p = np.zeros(len(y))
    for tr, te in GroupKFold(FOLDS).split(X, y, groups):
        m = _model().fit(X.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(X.iloc[te][cols])[:, 1]
    return float(roc_auc_score(y, p))


def transfer(Xa, ya, Xb, yb, cols) -> float:
    from sklearn.metrics import roc_auc_score

    cols = [c for c in _usable(Xa, cols)]
    if not cols:
        return 0.5
    m = _model().fit(Xa[cols], ya)
    return float(roc_auc_score(yb, m.predict_proba(Xb[cols])[:, 1]))


def top_features(X, y, cols, k=6) -> list[tuple[str, float]]:
    cols = _usable(X, cols)
    if not cols:
        return []
    m = _model().fit(X[cols], y)
    w = m[-1].coef_[0]
    o = np.argsort(-np.abs(w))[:k]
    return [(cols[i], round(float(w[i]), 3)) for i in o]


def single_aurocs(X, y, cols) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    return {c: float(roc_auc_score(y, X[c])) for c in _usable(X, cols)}


def stats(d: pd.DataFrame, X: pd.DataFrame) -> dict:
    out = {}
    for c, g in d.groupby("cls"):
        x = X.loc[g.index]
        out[c] = {"n": len(g),
                  "median_line_len": float(np.expm1(x.log_line_len_median).median()),
                  "share_newline": float(x.has_newline.mean()),
                  "share_double_space": float((x.double_space_per_1k > 0).mean()),
                  "share_curly_quote": float(((x.curly_quote_per_1k + x.curly_apos_per_1k) > 0).mean()),
                  "share_em_dash": float((x.em_dash_per_1k > 0).mean()),
                  "share_non_ascii": float((x.non_ascii_per_1k > 0).mean()),
                  "median_chars": float(np.expm1(x.log_chars).median())}
    return out


# ------------------------------------------------------------------------------ verdict
def verdict(r: dict) -> dict:
    """Section 15.1, fixed before results. Model view only: it is what the detector reads."""
    out = {}
    for tr in r["train_sets"]:
        cv = r["sets"][tr]["model"]["cv"]["format"]
        flips = {b: r["transfer"][f"{tr}->{b}"]["format"] for b in r["bench_sets"]}
        exposed = cv >= EXPOSED
        flipped = [b for b, v in flips.items() if v <= FLIP]
        bench_cue = [b for b in r["bench_sets"] if r["sets"][b]["model"]["cv"]["format"] >= EXPOSED]
        if exposed and flipped:
            v = "problem"
        elif exposed or flipped or bench_cue:
            v = "watch"
        elif cv < CLEAR and all(x > FLIP for x in flips.values()):
            v = "not a problem"
        else:
            v = "watch"
        out[tr] = {"verdict": v, "train_cv_format": cv, "transfer_format": flips,
                   "benchmarks_with_own_cue": bench_cue}
    return out


def run(out: str) -> None:
    sets: dict[str, pd.DataFrame] = {"train_live": training_set("finetune_reduced"),
                                     "train_p14": training_set("step2_p")}
    trains = list(sets)
    benches = benchmarks()
    ch = choosing_texts()
    if ch is not None:
        benches["choosing"] = ch
    sets |= benches
    R = {"train_sets": trains, "bench_sets": list(benches), "sets": {}, "transfer": {}}
    X = {}
    for name, d in sets.items():
        views = {"model": d.text.map(normalise)} if name in trains else \
                {"raw": d.text, "model": d.text.map(normalise)}
        R["sets"][name] = {"n": int(len(d)), "n_ai": int(d.label.sum()),
                           "classes": d.cls.value_counts().to_dict()}
        for v, txt in views.items():
            F = table(txt)
            X[(name, v)] = F
            y, g = d.label.values, d.group.values
            R["sets"][name][v] = {
                "cv": {p: cv_auroc(F, y, g, cols) for p, cols in PROBES.items()},
                "cv_by_group": {k: cv_auroc(F, y, g, cols) for k, cols in GROUPS.items()},
                "top": top_features(F, y, CORE + LENGTH),
                "single": single_aurocs(F, y, CORE + LENGTH + EXTRA),
                "stats": stats(d, F)}
            print(name, v, {p: round(a, 3) for p, a in R["sets"][name][v]["cv"].items()},
                  flush=True)
    for a in trains:
        for b in benches:
            ya, yb = sets[a].label.values, sets[b].label.values
            R["transfer"][f"{a}->{b}"] = {p: transfer(X[(a, "model")], ya, X[(b, "model")], yb, c)
                                          for p, c in PROBES.items()}
            R["transfer"][f"{b}->{a}"] = {p: transfer(X[(b, "model")], yb, X[(a, "model")], ya, c)
                                          for p, c in PROBES.items()}
    for b in benches:
        for c in benches:
            if b != c:
                R["transfer"][f"{b}->{c} (raw)"] = {
                    p: transfer(X[(b, "raw")], sets[b].label.values, X[(c, "raw")],
                                sets[c].label.values, cols) for p, cols in PROBES.items()}
    R["verdict"] = verdict(R)
    with open(f"{out}.json", "w") as f:
        json.dump(R, f, indent=1, default=float)
    write_md(R, out)


def write_md(R: dict, out: str) -> None:
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    pc = lambda x: f"{100 * x:.0f}"  # noqa: E731
    L = ["# Formatting audit (docs section 15.1)", "",
         "Content-free logistic probe, grouped 5-fold cross-validation, AUROC (0.5 = no signal). "
         "*model* = text after our shared normaliser, which is what the detector reads; *raw* = "
         "text as the source gives it. Benchmarks: academic domains, choosing half only.", "",
         "## Verdict", ""]
    for tr, v in R["verdict"].items():
        L.append(f"- **{tr}: {v['verdict']}.** Format-only probe within the training set "
                 f"{f3(v['train_cv_format'])}; trained there, on the benchmarks: " +
                 ", ".join(f"{b} {f3(x)}" for b, x in v["transfer_format"].items()) +
                 (f"; benchmarks with their own cue: {', '.join(v['benchmarks_with_own_cue'])}"
                  if v["benchmarks_with_own_cue"] else ""))
    L += ["", "## Within each set (cross-validated AUROC)", "",
          "| set | view | n | format | format + length | length only | + extra | lines | spaces "
          "| quotes | dashes | unicode |", "|" + "---|" * 12]
    for s, r in R["sets"].items():
        for v in ("raw", "model"):
            if v in r:
                c, g = r[v]["cv"], r[v]["cv_by_group"]
                L.append(f"| {s} | {v} | {r['n']} | {f3(c['format'])} | {f3(c['format+length'])} "
                         f"| {f3(c['length'])} | {f3(c['format+length+extra'])} | " +
                         " | ".join(f3(g[k]) for k in ("lines", "spaces", "quotes", "dashes",
                                                        "unicode")) + " |")
    L += ["", "## Trained on one set, tested on another (model view unless marked)", "",
          "| direction | format | format + length | length only | + extra |", "|---|---|---|---|---|"]
    for k, r in R["transfer"].items():
        L.append(f"| {k} | {f3(r['format'])} | {f3(r['format+length'])} | {f3(r['length'])} "
                 f"| {f3(r['format+length+extra'])} |")
    L += ["", "## Strongest features (standardised weights, positive = AI; format + length)", ""]
    for s, r in R["sets"].items():
        for v in ("raw", "model"):
            if v in r:
                L.append(f"- {s}, {v}: " + ", ".join(f"{a} {w:+.2f}" for a, w in r[v]["top"]))
    L += ["", "## Format by class", "",
          "| set | view | class | n | median line length | with newline % | with double space % "
          "| curly quotes % | em dash % | non-ASCII % | median characters |", "|" + "---|" * 11]
    for s, r in R["sets"].items():
        for v in ("raw", "model"):
            if v in r:
                for c, x in sorted(r[v]["stats"].items()):
                    L.append(f"| {s} | {v} | {c} | {x['n']} | {x['median_line_len']:.0f} | "
                             f"{pc(x['share_newline'])} | {pc(x['share_double_space'])} | "
                             f"{pc(x['share_curly_quote'])} | {pc(x['share_em_dash'])} | "
                             f"{pc(x['share_non_ascii'])} | {x['median_chars']:.0f} |")
    L.append("")
    text = "\n".join(L)
    print(text)
    with open(f"{out}.md", "w") as f:
        f.write(text)


# ------------------------------------------------------------------------------ found afterwards
# Not part of the rules of section 15.1: found while reading the results (section 15.2).
GLUE = {"no space after a full stop": r"[a-z]{2}\.[A-Z][a-z]",
        "glued word of 20+ letters": r"\b[A-Za-z]{20,}\b"}


def glue(out: str) -> None:
    from sklearn.metrics import roc_auc_score

    from .paths import DOCS

    sets = {"train_live": training_set("finetune_reduced"), "train_p14": training_set("step2_p")}
    sets |= benchmarks()
    ch = choosing_texts()
    if ch is not None:
        sets["choosing"] = ch
    L = ["# Glued text: found after the rules of section 15.1 (docs section 15.2)", "",
         "Model view (after our normaliser). % of texts with at least one match; AUROC of the "
         "rate per 1,000 characters with AI as positive (below 0.5 = marks human text).", "",
         "| set | class | n | " + " | ".join(f"{k} %" for k in GLUE) + " |",
         "|" + "---|" * (3 + len(GLUE))]
    A = []
    for s, d in sets.items():
        t = d.text.map(normalise)
        rate = {k: t.map(lambda x, p=p: len(re.findall(p, x)) / max(len(x), 1) * 1000)
                for k, p in GLUE.items()}
        A.append(f"| {s} | " + " | ".join(f"{roc_auc_score(d.label, r):.3f}"
                                          for r in rate.values()) + " |")
        for c, g in d.groupby("cls"):
            L.append(f"| {s} | {c} | {len(g)} | " +
                     " | ".join(f"{100 * (rate[k].loc[g.index] > 0).mean():.1f}" for k in GLUE)
                     + " |")
    L += ["", "| set | " + " | ".join(f"AUROC, {k}" for k in GLUE) + " |",
          "|" + "---|" * (1 + len(GLUE)), *A, "", "## Our training sources, by source", "",
          "| set | source | label | n | no space after a full stop % |", "|---|---|---|---|---|"]
    for s in ("train_live", "train_p14"):
        d = sets[s]
        f = d.text.str.contains(GLUE["no space after a full stop"])
        for (src, lab), g in d.groupby(["source", "label"]):
            L.append(f"| {s} | {src} | {'AI' if lab else 'human'} | {len(g)} | "
                     f"{100 * f.loc[g.index].mean():.1f} |")
    L += ["", "## In the source documents (before windows)", ""]
    for n in ("pes2o", "theses_fr"):
        t = pd.read_parquet(DOCS / f"{n}.parquet", columns=["text"]).text
        L.append(f"- {n}: {100 * t.str.contains(GLUE['no space after a full stop']).mean():.1f} % "
                 f"of {len(t)} documents")
    L.append("")
    text = "\n".join(L)
    print(text)
    with open(f"{out}.md", "w") as f:
        f.write(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/format_audit")
    ap.add_argument("--glue", action="store_true", help="the check found afterwards")
    a = ap.parse_args()
    glue(a.out + "_glue") if a.glue else run(a.out)


if __name__ == "__main__":
    main()
