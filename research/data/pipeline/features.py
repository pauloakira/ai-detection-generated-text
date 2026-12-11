"""Step 2b: per-window model features, cached as parquet so training never re-runs models.

    python -m pipeline.features gpt2         # GPT-2 LM features
    python -m pipeline.features modernbert   # ModernBERT detector logits
    python -m pipeline.features modernbert_ft  # fine-tuned ModernBERT (pipeline.finetune)

GPT-2 (openai-community/gpt2), per window, identical maths to
research/spikes/runtime/common.py `LMFeatures` + `reduce`:
    ids = tokenizer(text).input_ids[:512]   (no BOS prepended; first token is not scored)
    ll_t      log p(x_t | x_<t)
    lr_t      log(rank of x_t), rank 1 = most likely
    ent_t     entropy of the predictive distribution
    mu_t      E_p[log p],  var_t = Var_p[log p]
    log_ppl         = -mean(ll)
    log_rank        = mean(lr)
    entropy         = mean(ent)
    fastdetect_crit = (sum(ll) - sum(mu)) / sqrt(sum(var))     (Fast-DetectGPT analytic)
    plus diagnostics not used by the model: n_tokens, ll_std

ModernBERT (GeorgeDrayson/modernbert-ai-detection):
    tokenizer(text, truncation=True, max_length=512); logits[:, 1] - logits[:, 0]

Runs on MPS in fp16 when available (else CPU fp32); logits are upcast to fp32 for the
softmax maths. Windows are sorted by length and batched to minimise padding. Output is
written in parts (resumable): FEATURES/<model>/part-*.parquet keyed by win_id.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import FEATURES, WINDOWS, ensure_dirs, setup_hf_env
from .textnorm import MAX_TOKENS

GPT2 = "openai-community/gpt2"
MODERNBERT = "GeorgeDrayson/modernbert-ai-detection"
PART = 4096


def ft_model_dir() -> Path:
    """Fine-tuned ModernBERT weights: $AIDETECT_FT_MODEL, else the newest <SSD>/models/modernbert-ft-2*."""
    import os

    from .paths import SSD
    if os.environ.get("AIDETECT_FT_MODEL"):
        return Path(os.environ["AIDETECT_FT_MODEL"])
    dirs = sorted((SSD / "models").glob("modernbert-ft-2*"))
    if not dirs:
        raise FileNotFoundError("no fine-tuned model under <SSD>/models/")
    return dirs[-1]


def repo_for(which: str) -> str:
    return {"gpt2": GPT2, "modernbert": MODERNBERT}.get(which) or str(ft_model_dir())


def _device():
    import torch

    if torch.cuda.is_available():          # Modal (pipeline.features_modal); as bench.score
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def gpt2_batch_features(model, ids, mask):
    """ids, mask: [B, T] on device. Returns dict of [B] numpy arrays."""
    import torch

    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        labels = ids[:, 1:]
        m = mask[:, 1:].float()
        lp = torch.log_softmax(logits, -1)
        ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        rank = (lp > ll.unsqueeze(-1)).sum(-1).float() + 1.0
        p = lp.exp()
        mu = (p * lp).sum(-1)
        var = (p * lp.square()).sum(-1) - mu.square()
        del logits, lp, p
        n = m.sum(-1)
        s = lambda x: (x * m).sum(-1)  # noqa: E731
        ll_mean = s(ll) / n
        out = {
            "log_ppl": -ll_mean,
            "log_rank": s(torch.log(rank)) / n,
            "entropy": s(-mu) / n,
            "fastdetect_crit": (s(ll) - s(mu)) / torch.sqrt(s(var)),
            "n_tokens": n + 1,
            "ll_std": torch.sqrt(s((ll - ll_mean.unsqueeze(-1)).square() * m) / n),
        }
        return {k: v.cpu().double().numpy() for k, v in out.items()}


def run(which: str, batch_tokens: int) -> None:
    setup_hf_env(offline=True)
    ensure_dirs()
    import torch
    from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                              AutoTokenizer)

    out_dir = FEATURES / which
    out_dir.mkdir(parents=True, exist_ok=True)
    win = pd.read_parquet(WINDOWS / "windows.parquet", columns=["win_id", "text"])
    done = set()
    for p in out_dir.glob("part-*.parquet"):
        done |= set(pd.read_parquet(p, columns=["win_id"]).win_id)
    win = win[~win.win_id.isin(done)].reset_index(drop=True)
    print(f"[features:{which}] {len(win)} windows to do ({len(done)} cached)", flush=True)
    if win.empty:
        return
    dev, dtype = _device()
    repo = repo_for(which)
    tok = AutoTokenizer.from_pretrained(repo)
    if which == "gpt2":
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(dev).eval()
        enc = [tok(t).input_ids[:MAX_TOKENS] for t in win.text]
        pad = tok.eos_token_id
    else:
        model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=dtype)
        model = model.to(dev).eval()
        enc = [tok(t, truncation=True, max_length=MAX_TOKENS).input_ids for t in win.text]
        pad = tok.pad_token_id
    lens = np.array([len(e) for e in enc])
    part_id = len(list(out_dir.glob("part-*.parquet")))
    for c0 in range(0, len(win), PART):
        idx = np.arange(c0, min(c0 + PART, len(win)))
        idx = idx[np.argsort(lens[idx])]
        rows: dict[str, list] = {}
        t0 = time.time()
        i = 0
        while i < len(idx):
            bs = max(1, batch_tokens // max(int(lens[idx[min(i + 63, len(idx) - 1)]]), 1))
            b = idx[i : i + bs]
            L = int(lens[b].max())
            ids = torch.full((len(b), L), pad, dtype=torch.long)
            mask = torch.zeros((len(b), L), dtype=torch.long)
            for j, k in enumerate(b):
                ids[j, : lens[k]] = torch.tensor(enc[k])
                mask[j, : lens[k]] = 1
            ids, mask = ids.to(dev), mask.to(dev)
            if which == "gpt2":
                f = gpt2_batch_features(model, ids, mask)
            else:
                with torch.no_grad():
                    lg = model(input_ids=ids, attention_mask=mask).logits.float()
                f = {"logit_1_minus_0": (lg[:, 1] - lg[:, 0]).cpu().double().numpy()}
            rows.setdefault("win_id", []).extend(win.win_id.values[b])
            for k, v in f.items():
                rows.setdefault(k, []).extend(v.tolist())
            i += len(b)
        pd.DataFrame(rows).to_parquet(out_dir / f"part-{part_id:04d}.parquet", index=False)
        part_id += 1
        dt = time.time() - t0
        print(f"[features:{which}] {c0 + len(idx)}/{len(win)}  {len(idx) / dt:.0f} win/s",
              flush=True)


def load(which: str) -> pd.DataFrame:
    parts = sorted((FEATURES / which).glob("part-*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in parts]).drop_duplicates("win_id")


if __name__ == "__main__":
    which = sys.argv[1]
    run(which, batch_tokens=int(sys.argv[2]) if len(sys.argv) > 2 else
        (4096 if which == "gpt2" else 16384))
