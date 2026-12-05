"""Diagnose how one external document's windows score, against the reference corpora.

    python -m pipeline.diagnose <windows.json> --version <cal-version> --out <dir>
        [--heuristic <heuristic.json>]

<windows.json>: [{"i", "chapter", "words", "text"}, ...] — e.g. the backend's own windows,
dumped read-only. Nothing is written to the datasets or the repo; per-window results go to
<out>/diagnosis.parquet (no text) and a summary to <out>/summary.json.

Per window it computes the cached-pipeline features (GPT-2, ModernBERT), each detector's
calibrated P(AI), the fused P(AI), the backend's *uncalibrated default* scores (replicating
backend/app/domain/calibration.py defaults), and text-quality indicators used to separate
PDF formula debris from prose:
    tok_per_word    GPT-2 tokens per whitespace word
    short_frac      share of words with <= 2 characters
    alpha_frac      share of words that are purely alphabetic (allowing trailing punctuation)
    oov_frac        share of alphabetic words (>= 3 letters, lower-cased) not in the reference
                    vocabulary (words seen >= 3 times in human train windows)
    math_frac       share of characters that are maths symbols, Greek letters or combining marks
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .paths import CALIBRATION, WINDOWS, setup_hf_env
from .textnorm import MAX_TOKENS, normalise

_TRAIL = re.compile(r"^[\(\[\"'“‘]*([A-Za-z]+(?:[-'’][A-Za-z]+)*)[\)\]\"'”’.,;:!?]*$")
_MATH = set("=+−-*/^_<>≤≥≈∑∫∏√∂∞±×÷∈∉⊂⊆∀∃∇|{}[]“”`")


def quality(texts: list[str], vocab: set[str], tok) -> pd.DataFrame:
    rows = []
    for t in texts:
        words = t.split()
        n = max(len(words), 1)
        alpha = [m.group(1).lower() for w in words if (m := _TRAIL.match(w))]
        long_alpha = [w for w in alpha if len(w) >= 3]
        mathc = sum(1 for c in t if c in _MATH or unicodedata.category(c) == "Mn"
                    or "GREEK" in unicodedata.name(c, ""))
        rows.append({
            "tok_per_word": len(tok(t).input_ids) / n,
            "short_frac": sum(len(w) <= 2 for w in words) / n,
            "alpha_frac": len(alpha) / n,
            "oov_frac": (sum(w not in vocab for w in long_alpha) / len(long_alpha))
            if long_alpha else 1.0,
            "math_frac": mathc / max(len(t), 1),
        })
    return pd.DataFrame(rows)


def reference_vocab(min_count: int = 3) -> set[str]:
    win = pd.read_parquet(WINDOWS / "windows.parquet", columns=["text", "split", "label"])
    c: Counter[str] = Counter()
    for t in win[(win.split == "train") & (win.label == 0)].text:
        c.update(m.group(1).lower() for w in t.split() if (m := _TRAIL.match(w)))
    return {w for w, k in c.items() if k >= min_count}


def model_features(texts: list[str], mb_source: str = "modernbert") -> pd.DataFrame:
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                              AutoTokenizer)

    from .features import GPT2, MODERNBERT, _device, ft_model_dir, gpt2_batch_features

    dev, dtype = _device()
    rows: dict[str, list] = {}
    tok = AutoTokenizer.from_pretrained(GPT2)
    lm = AutoModelForCausalLM.from_pretrained(GPT2, dtype=dtype).to(dev).eval()
    for i in range(0, len(texts), 4):
        enc = [tok(t).input_ids[:MAX_TOKENS] for t in texts[i:i + 4]]
        L = max(map(len, enc))
        ids = torch.full((len(enc), L), tok.eos_token_id)
        mask = torch.zeros((len(enc), L), dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, :len(e)] = torch.tensor(e)
            mask[j, :len(e)] = 1
        for k, v in gpt2_batch_features(lm, ids.to(dev), mask.to(dev)).items():
            rows.setdefault(k, []).extend(v.tolist())
    del lm
    mb_repo = MODERNBERT if mb_source == "modernbert" else str(ft_model_dir())
    mt = AutoTokenizer.from_pretrained(mb_repo)
    mb = AutoModelForSequenceClassification.from_pretrained(mb_repo, dtype=dtype).to(dev).eval()
    for i in range(0, len(texts), 8):
        enc = mt(texts[i:i + 8], truncation=True, max_length=MAX_TOKENS, padding=True,
                 return_tensors="pt").to(dev)
        with torch.no_grad():
            lg = mb(**enc).logits.float()
        rows.setdefault("logit", []).extend((lg[:, 1] - lg[:, 0]).cpu().tolist())
    f = pd.DataFrame(rows)
    f["log_likelihood"] = -f["log_ppl"]
    return f


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def apply_calibration(f: pd.DataFrame, texts: list[str], cal: dict, base: Path) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    for d in ("lm_features_gpt2", "modernbert"):
        c = cal["detectors"][d]
        x = (f[c["features"]].values - np.array(c["scaler"]["mean"])) / np.array(c["scaler"]["std"])
        out[d] = sig(x @ np.array(c["coef"]) + c["intercept"])
    tf = joblib.load(base / cal["detectors"]["classical_tfidf"]["joblib_path"])
    out["classical_tfidf"] = tf.predict_proba(texts)[:, 1]
    fu = cal["fusion"]
    out["fused"] = sig(fu["intercept"] + sum(c * out[d] for c, d in zip(fu["coef"], fu["detectors"])))
    return out


def app_default(f: pd.DataFrame, heur: pd.DataFrame | None) -> pd.Series:
    """backend/app/domain/calibration.py defaults (uncalibrated), weights as in fuse()."""
    g = sig(1.6 * (f.fastdetect_crit - 2.3))
    m = sig(f.logit - 2.4)
    if heur is None:
        return (g + m) / 2
    # fuse(): _DEFAULT_WEIGHTS {"heuristic_baseline": 0.25} is *overridden* by the signal
    # weights passed in (1.0, or 0.5 for very short text), so the heuristic counts fully.
    w = heur.heur_w.values
    return (g + m + w * heur.heur.values) / (2 + w)


def band(p, lo, hi):
    return np.where(p >= hi, "likely_ai", np.where(p >= lo, "uncertain", "likely_human"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("windows", type=Path)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--heuristic", type=Path)
    a = ap.parse_args()
    setup_hf_env()
    a.out.mkdir(parents=True, exist_ok=True)
    base = CALIBRATION / a.version
    cal = json.loads((base / "calibration.json").read_text())
    ws = pd.DataFrame(json.loads(a.windows.read_text()))
    texts = [normalise(t) for t in ws.text]
    f = model_features(texts, "modernbert_ft" if cal["detectors"]["modernbert"].get("model_sha256") else "modernbert")
    from transformers import AutoTokenizer

    from .features import GPT2
    q = quality(texts, reference_vocab(), AutoTokenizer.from_pretrained(GPT2))
    p = apply_calibration(f, texts, cal, base)
    heur = pd.DataFrame(json.loads(a.heuristic.read_text())) if a.heuristic else None
    d = pd.concat([ws.drop(columns="text"), f, q, p.add_prefix("p_")], axis=1)
    d["app_default"] = np.asarray(app_default(f, heur))
    if heur is not None:
        d["heur"] = heur.heur.values
    d.to_parquet(a.out / "diagnosis.parquet", index=False)
    print(f"[diagnose] {len(d)} windows -> {a.out}/diagnosis.parquet")


if __name__ == "__main__":
    main()
