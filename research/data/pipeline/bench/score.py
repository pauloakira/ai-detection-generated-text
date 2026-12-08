"""Score texts exactly as the app does, with one published calibration.

Per text:
    windows  pipeline.textnorm.windows (normalise -> 400-word windows, 50 overlap); windows
             whose share of word-like tokens is < 0.5 are skipped, as the app's is_scorable does
             (backend/app/domain/windowing.py)
    features GPT-2 (openai-community/gpt2 at the calibration's revision): log-likelihood,
             log-rank, entropy, Fast-DetectGPT criterion; ModernBERT logit[1]-logit[0] from the
             weights the calibration names (local fine-tune verified by sha256, never the Hub
             model in its place); both truncate to 512 tokens
    per-detector P(AI)  the calibration's scaler + logistic map; TF-IDF from its joblib
    fused    the calibration's fusion
    per text mean over its scorable windows (`fused`, `p_<detector>`), plus `fused_max`
             and the app's band from the published operating points (on the mean)

Identical texts are scored once. Device: CUDA (fp16), else MPS (fp16), else CPU (fp32);
the calibration was fitted on MPS fp16 features.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ..textnorm import MAX_TOKENS, normalise, windows

DETECTORS = ("lm_features_gpt2", "modernbert", "classical_tfidf")
GPT2 = "openai-community/gpt2"
_WORD_LIKE = re.compile(r"[^\W\d_]{2,}(?:['’-][^\W\d_]+)*")
MIN_WORD_SHARE = 0.5


def word_share(text: str) -> float:
    toks = text.split()
    if not toks:
        return 0.0
    return sum(bool(_WORD_LIKE.fullmatch(t.strip(".,;:!?()[]\"“”'’"))) for t in toks) / len(toks)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


class Calibration:
    """calibration.json + classical_tfidf.joblib of one published version (read-only)."""

    def __init__(self, cal_dir: Path):
        import joblib

        self.dir = Path(cal_dir)
        self.raw = json.loads((self.dir / "calibration.json").read_text())
        self.version = self.raw["version"]
        self.tfidf = joblib.load(self.dir / self.raw["detectors"]["classical_tfidf"]["joblib_path"])
        self.thresholds = {round(o["target_fpr"], 4): float(o["threshold"])
                           for o in self.raw["operating_points"]}

    def detector_probs(self, f: pd.DataFrame, texts: list[str]) -> pd.DataFrame:
        out = pd.DataFrame(index=f.index)
        for d in ("lm_features_gpt2", "modernbert"):
            c = self.raw["detectors"][d]
            x = (f[c["features"]].values - np.array(c["scaler"]["mean"])) / np.array(c["scaler"]["std"])
            out[d] = sig(x @ np.array(c["coef"]) + c["intercept"])
        out["classical_tfidf"] = self.tfidf.predict_proba(texts)[:, 1] if texts else []
        fu = self.raw["fusion"]
        out["fused"] = sig(fu["intercept"] + sum(c * out[d].values
                                                 for c, d in zip(fu["coef"], fu["detectors"])))
        return out

    def band(self, p: np.ndarray) -> np.ndarray:
        hi, lo = self.thresholds[0.01], self.thresholds[0.05]
        return np.where(p >= hi, "likely_ai", np.where(p >= lo, "uncertain", "likely_human"))


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def _batches(lens: np.ndarray, batch_tokens: int) -> Iterable[np.ndarray]:
    """Indices sorted by length, cut so each batch holds about batch_tokens padded tokens."""
    order = np.argsort(lens, kind="stable")
    i = 0
    while i < len(order):
        L = int(lens[order[min(i + 63, len(order) - 1)]]) or 1
        bs = max(1, min(256, batch_tokens // L))
        yield order[i:i + bs]
        i += bs


class ModelFeatures:
    """GPT-2 features + ModernBERT logit for a list of window texts (the cached-pipeline maths:
    pipeline.features.gpt2_batch_features and the logit difference)."""

    def __init__(self, cal: Calibration, models_root: Path | None, device: str | None = None,
                 gpt2: bool = True):
        import torch
        from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                                  AutoTokenizer)

        dev, dtype = _device()
        if device:
            dev, dtype = device, (torch.float32 if device == "cpu" else torch.float16)
        self.dev, self.torch, self.gpt2 = dev, torch, None
        if gpt2:   # gpt2=False: ModernBERT logit only (GPT-2 columns stay NaN)
            g = cal.raw["detectors"]["lm_features_gpt2"]
            grev = g.get("revision") or None
            self.gtok = AutoTokenizer.from_pretrained(g.get("model", GPT2), revision=grev)
            self.gpt2 = AutoModelForCausalLM.from_pretrained(g.get("model", GPT2), revision=grev,
                                                             dtype=dtype).to(dev).eval()
        m = cal.raw["detectors"]["modernbert"]
        if m.get("model_sha256"):
            if models_root is None:
                raise FileNotFoundError("calibration names local ModernBERT weights; pass models_root")
            path = Path(models_root) / m["model"]
            got = sha256_file(path / "model.safetensors")
            if got != m["model_sha256"]:
                raise ValueError(f"{path}/model.safetensors sha256 {got[:12]}… != calibration "
                                 f"{m['model_sha256'][:12]}…")
            src, rev = str(path), None
        else:
            src, rev = m["model"], (m.get("revision") or None)
        self.mb_source = {"model": m["model"], "sha256": m.get("model_sha256"), "revision": rev}
        self.mtok = AutoTokenizer.from_pretrained(src, revision=rev)
        self.mb = AutoModelForSequenceClassification.from_pretrained(
            src, revision=rev, dtype=dtype).to(dev).eval()

    def __call__(self, texts: list[str], gpt2_tokens: int | None = None,
                 mb_tokens: int = 16384) -> pd.DataFrame:
        from ..features import gpt2_batch_features

        torch = self.torch
        # GPT-2 materialises [batch, tokens, 50257] logits several times over: 4096 tokens per
        # batch on MPS (as pipeline.features), 8192 on a 24 GB CUDA card
        gpt2_tokens = gpt2_tokens or (8192 if self.dev == "cuda" else 4096)
        n = len(texts)
        out = {k: np.full(n, np.nan) for k in
               ("log_ppl", "log_rank", "entropy", "fastdetect_crit", "n_tokens", "ll_std", "logit")}
        enc = [self.gtok(t).input_ids[:MAX_TOKENS] for t in texts] if self.gpt2 else []
        lens = np.array([len(e) for e in enc])
        pad = self.gtok.eos_token_id if self.gpt2 else 0
        for b in (_batches(lens, gpt2_tokens) if self.gpt2 else []):
            L = int(lens[b].max())
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for j, k in enumerate(b):
                ids[j, :lens[k]] = torch.tensor(enc[k])
                mask[j, :lens[k]] = 1
            for k, v in gpt2_batch_features(self.gpt2, ids.to(self.dev), mask.to(self.dev)).items():
                out[k][b] = v
        enc = [self.mtok(t, truncation=True, max_length=MAX_TOKENS).input_ids for t in texts]
        lens = np.array([len(e) for e in enc])
        pad = self.mtok.pad_token_id
        for b in _batches(lens, mb_tokens):
            L = int(lens[b].max())
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for j, k in enumerate(b):
                ids[j, :lens[k]] = torch.tensor(enc[k])
                mask[j, :lens[k]] = 1
            with torch.no_grad():
                lg = self.mb(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev)).logits.float()
            out["logit"][b] = (lg[:, 1] - lg[:, 0]).cpu().double().numpy()
        f = pd.DataFrame(out)
        f["log_likelihood"] = -f["log_ppl"]
        return f


def split_windows(texts: pd.Series) -> pd.DataFrame:
    """One row per scorable window: tix (row in `texts`), n_words, text."""
    rows = []
    for tix, t in zip(texts.index, texts.values):
        for w in windows(t):
            if word_share(w.text) >= MIN_WORD_SHARE:
                rows.append((tix, w.n_words, w.text))
    return pd.DataFrame(rows, columns=["tix", "n_words", "text"])


def score_texts(df: pd.DataFrame, cal: Calibration, features: Callable[[list[str]], pd.DataFrame],
                chunk: int = 4096, deadline: float | None = None,
                log: Callable[[str], None] = print) -> pd.DataFrame:
    """df: [text_id, text, ...]. Returns one row per text_id (metadata columns kept, text dropped):
    fused, fused_max, p_<detector>, n_windows, n_words, band. Unscorable texts get NaN scores.
    Stops between chunks once time.time() > deadline and returns what is done (`done` column)."""
    t0 = time.time()
    uniq = df.drop_duplicates("text")[["text"]].reset_index(drop=True)
    uniq["n_words_text"] = [len(normalise(t).split()) for t in uniq.text]
    res = []
    done_upto = 0
    for c0 in range(0, len(uniq), chunk):
        if deadline and time.time() > deadline:
            log(f"[bench] deadline reached after {c0} unique texts")
            break
        part = uniq.iloc[c0:c0 + chunk]
        w = split_windows(part.text)
        if len(w):
            f = features(w.text.tolist())
            p = cal.detector_probs(f, w.text.tolist())
            w = pd.concat([w.drop(columns="text"), p.add_prefix("p_")], axis=1)
            g = w.groupby("tix")
            agg = g[[f"p_{d}" for d in DETECTORS] + ["p_fused"]].mean()
            agg["fused_max"] = g["p_fused"].max()
            agg["n_windows"] = g.size()
            res.append(agg)
        done_upto = c0 + len(part)
        rate = done_upto / max(time.time() - t0, 1e-9)
        log(f"[bench] {done_upto}/{len(uniq)} unique texts, {rate:.1f} texts/s")
    s = pd.concat(res) if res else pd.DataFrame()
    s = s.rename(columns={"p_fused": "fused"}).reindex(uniq.index)
    uniq = pd.concat([uniq, s], axis=1)
    uniq["n_windows"] = uniq["n_windows"].fillna(0).astype(int)
    uniq["done"] = uniq.index < done_upto
    uniq["band"] = np.where(uniq.fused.notna(), cal.band(uniq.fused.fillna(0).values), "unscored")
    out = df.drop(columns=[c for c in ("n_words",) if c in df]).merge(
        uniq, on="text", how="left").drop(columns="text")
    return out.rename(columns={"n_words_text": "n_words"})
