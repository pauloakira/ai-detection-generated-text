"""Fine-tune the ModernBERT detector (plain PyTorch + transformers; CUDA, MPS or CPU).

    python -m pipeline.finetune export                 # -> <SSD>/datasets/finetune/ft_data.parquet
    python -m pipeline.finetune train --data ft_data.parquet --out DIR [--max-steps N]
    python -m pipeline.finetune_modal ...              # same `train` on a rented GPU (Modal)

Data (export):
    Only split == "train" windows (public corpora + our own generations). The train split's
    document groups are divided by a hash of group_id:
        ft    (~70%)  fine-tuning data
        fuse  (~30%)  never seen by the fine-tune; train.py fits the per-detector maps and the
                      fusion on these rows, so the fused weights are not fitted on memorised
                      scores. A 1,500-window slice of fuse is the monitoring set (loss/AUROC
                      per epoch; no checkpoint selection).
    Held-out generators (grok-4.3, phi, gpt4, cohere-chat), DetectRL-X, unseen fields, calib,
    test and adversarial windows are not in split == "train" and are never exported.

Training:
    Starts from GeorgeDrayson/modernbert-ai-detection (BASE), or any ModernBERT checkpoint given
    with --base (pin it with --base-revision). A detector with a single sigmoid output is turned
    into the two-class head the pipeline and the app expect, with the same scores. --micro-batch
    splits each batch to fit memory; the gradient is the full batch's. Each epoch every ft window appears once;
    with probability CROP_P it is replaced by a random contiguous crop of 40-200 words (same
    label), so short texts are seen in training. Class-weighted cross-entropy (balanced),
    AdamW lr 2e-5, linear warm-up/decay, bf16 autocast on CUDA/MPS, max 512 tokens.

Staying close to the start (docs section 13; all off by default):
    --anchor K         after each step, weights move back toward the start by lr x K of the distance
    --llrd D           learning rate x D per layer going down from the head (embeddings lowest)
    --freeze-layers N  the embeddings and the N lowest layers do not train
    --noise-p P        with probability P a text gets light random typos or word edits, whatever its
                       label, so the noise itself says nothing about who wrote it
    --avg-from F       also save the mean of the weights over the last 1 - F of the run (out/avg)

Four classes (docs section 16): --num-labels 4 with labels 0 human, 1 machine-edited human, 2 AI,
3 edited AI. The head starts so that P(2) + P(3) equals the starting P(AI); the monitor and every
score read s = P(2) + P(3) as logit logsumexp(z2, z3) - logsumexp(z0, z1), which for two classes
is z1 - z0. --balanced draws each batch as batch / K windows per class; --supcon W adds
W x the supervised contrastive loss (temperature SUPCON_T) on the head's normalised pooled input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "GeorgeDrayson/modernbert-ai-detection"
MAX_TOKENS = 512
FT_SHARE = 0.70
CROP_P = 0.5
CROP_WORDS = (40, 200)
N_MONITOR = 1500
SEED = 13
SUPCON_T = 0.1


def ft_role(group_id: str) -> str:
    u = int(hashlib.sha1(f"ft:{group_id}".encode()).hexdigest()[:12], 16) / 16**12
    return "ft" if u < FT_SHARE else "fuse"


def export(out: Path | None = None) -> Path:
    from .paths import DATASETS, WINDOWS

    win = pd.read_parquet(WINDOWS / "windows.parquet",
                          columns=["win_id", "group_id", "split", "label", "source", "text",
                                   "year"])
    from .lang import is_english
    tr = win[win.split == "train"].copy()
    eng = tr.text.map(is_english)
    print(f"[finetune] export: dropping {int((~eng).sum())} non-English train windows", flush=True)
    tr = tr[eng]
    # human text dated 2022 or later could already be LLM-assisted; undated public-benchmark
    # humans (RAID, MAGE: collected before 2022) are kept
    late = (tr.label == 0) & (tr.year >= 2022)
    print(f"[finetune] export: dropping {int(late.sum())} human train windows dated 2022+",
          flush=True)
    tr = tr[~late]
    tr["role"] = tr.group_id.map(ft_role)
    rng = np.random.default_rng(SEED)
    fuse_idx = tr.index[tr.role == "fuse"].to_numpy()
    mon = rng.choice(fuse_idx, size=min(N_MONITOR, len(fuse_idx)), replace=False)
    tr.loc[mon, "role"] = "monitor"
    out = out or DATASETS / "finetune" / "ft_data.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    # only ft + monitor rows leave this machine; fuse ids are kept locally for train.py
    tr[tr.role.isin(["ft", "monitor"])][["win_id", "role", "label", "text"]].to_parquet(
        out, index=False)
    tr[["win_id", "group_id", "role", "label", "source"]].to_parquet(
        out.with_name("ft_roles.parquet"), index=False)
    print(f"[finetune] export: {tr.role.value_counts().to_dict()} -> {out}", flush=True)
    return out


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.bfloat16
    return "cpu", None


def _crop(text: str, rng: np.random.Generator) -> str:
    w = text.split()
    lo, hi = CROP_WORDS
    if len(w) <= lo:
        return text
    n = int(rng.integers(lo, min(hi, len(w)) + 1))
    s = int(rng.integers(0, len(w) - n + 1))
    return " ".join(w[s:s + n])


def add_noise(text: str, rng: np.random.Generator) -> str:
    """Generic edits to 3-15 % of the words: typos (swap, drop, double or replace one letter), or
    word edits (drop, double, swap with the next). Not a copy of any benchmark's attack."""
    w = text.split()
    if len(w) < 5:
        return text
    pick = np.flatnonzero(rng.random(len(w)) < rng.uniform(0.03, 0.15))
    typos = rng.random() < 0.5
    for i in pick[::-1]:
        op = int(rng.integers(4 if typos else 3))
        if typos:
            t = w[i]
            if len(t) < 4:
                continue
            j = int(rng.integers(1, len(t) - 1))
            w[i] = (t[:j] + t[j + 1] + t[j] + t[j + 2:] if op == 0 else
                    t[:j] + t[j + 1:] if op == 1 else
                    t[:j] + t[j] + t[j:] if op == 2 else
                    t[:j] + chr(int(rng.integers(97, 123))) + t[j + 1:])
        elif op == 0:
            del w[i]
        elif op == 1:
            w.insert(i, w[i])
        elif i + 1 < len(w):
            w[i], w[i + 1] = w[i + 1], w[i]
    return " ".join(w)


def two_class_head(model):
    """Single-logit detector (P(AI) = sigmoid(z)) -> two classes with logit[1] - logit[0] = z, so
    softmax gives the same P(AI). Two-class models are returned unchanged."""
    import torch

    n = model.config.num_labels
    if n == 2:
        return model
    if n != 1:
        raise ValueError(f"expected a 1- or 2-class head, got {n} labels")
    old = model.classifier
    new = torch.nn.Linear(old.in_features, 2, bias=old.bias is not None,
                          dtype=old.weight.dtype, device=old.weight.device)
    half = torch.tensor([[-0.5], [0.5]], dtype=old.weight.dtype, device=old.weight.device)
    with torch.no_grad():
        new.weight.copy_(half * old.weight)
        if old.bias is not None:
            new.bias.copy_(half[:, 0] * old.bias)
    model.classifier = new
    model.num_labels = 2
    model.config.id2label = {0: "human", 1: "ai"}
    model.config.label2id = {"human": 0, "ai": 1}
    model.config.problem_type = "single_label_classification"
    return model


def multi_class_head(model, k: int):
    """Two-class head -> k classes (k even): rows [w0]*k/2 + [w1]*k/2, so the summed upper
    half has the same probability as class 1 had."""
    import torch

    model = two_class_head(model)
    if k == 2:
        return model
    old = model.classifier
    new = torch.nn.Linear(old.in_features, k, bias=old.bias is not None,
                          dtype=old.weight.dtype, device=old.weight.device)
    rows = [0] * (k // 2) + [1] * (k // 2)
    with torch.no_grad():
        new.weight.copy_(old.weight[rows])
        if old.bias is not None:
            new.bias.copy_(old.bias[rows])
    model.classifier = new
    model.num_labels = k
    names = ["human", "edited_human", "ai", "edited_ai"] if k == 4 else [f"c{i}" for i in range(k)]
    model.config.id2label = dict(enumerate(names))
    model.config.label2id = {n: i for i, n in enumerate(names)}
    model.config.num_labels = k
    return model


def ai_logit(lg):
    """logit of P(upper half of the classes): z1 - z0 for two classes."""
    k = lg.shape[1]
    return lg[:, k // 2:].logsumexp(1) - lg[:, :k // 2].logsumexp(1)


def supcon_loss(f, y, t: float = SUPCON_T):
    """Supervised contrastive loss (Khosla et al. 2020) over a batch: f (n, d), y (n,)."""
    import torch
    import torch.nn.functional as F

    z = F.normalize(f.float(), dim=1)
    sim = z @ z.T / t
    n = len(y)
    self_ = torch.eye(n, dtype=torch.bool, device=f.device)
    pos = (y[:, None] == y[None, :]) & ~self_
    sim = sim.masked_fill(self_, float("-inf"))
    logp = sim - sim.logsumexp(1, keepdim=True)
    has = pos.any(1)
    per = -(logp.masked_fill(~pos, 0).sum(1)[has] / pos.sum(1)[has])
    return per.mean() if has.any() else sim.new_zeros(())


def param_depth(name: str, n_layers: int) -> int:
    """0 = embeddings, 1..n = encoder layers, n + 1 = everything above them (final norm, head)."""
    if "embeddings" in name:
        return 0
    if ".layers." in name:
        return int(name.split(".layers.")[1].split(".")[0]) + 1
    return n_layers + 1


def param_groups(model, lr: float, llrd: float = 1.0, freeze_layers: int = 0) -> list[dict]:
    """Optimizer groups, one per depth; freezes the embeddings and the lowest layers if asked."""
    n = model.config.num_hidden_layers
    by: dict[int, list] = {}
    for name, p in model.named_parameters():
        d = param_depth(name, n)
        if freeze_layers and d <= freeze_layers:
            p.requires_grad_(False)
            continue
        by.setdefault(d, []).append(p)
    return [{"params": ps, "lr": lr * llrd ** (n + 1 - d)} for d, ps in sorted(by.items())]


def pull_to_start(opt, start: dict, strength: float) -> None:
    """Decoupled L2 toward the starting weights: p -= lr * strength * (p - p0)."""
    import torch

    with torch.no_grad():
        for g in opt.param_groups:
            k = min(1.0, g["lr"] * strength)
            for p in g["params"]:
                p.lerp_(start[p], k)


def batch_backward(forward, texts: list[str], y, cw, micro: int) -> float:
    """Backward pass of the class-weighted mean loss of a batch, `micro` texts at a time.
    Dividing by the whole batch's weight makes the accumulated gradient equal the full one."""
    import torch.nn.functional as F

    total_w, loss_sum = cw[y].sum(), 0.0
    for i in range(0, len(texts), micro):
        loss = F.cross_entropy(forward(texts[i:i + micro]).float(), y[i:i + micro], weight=cw,
                               reduction="sum") / total_w
        loss.backward()
        loss_sum += loss.item()
    return loss_sum


def train(data: Path, out: Path, epochs: float = 2.0, batch: int = 32, lr: float = 2e-5,
          max_steps: int | None = None, log_every: int = 25, base: str = BASE,
          base_revision: str | None = None, micro_batch: int = 0, warmup: float = 0.06,
          anchor: float = 0.0, llrd: float = 1.0, freeze_layers: int = 0,
          avg_from: float = 1.0, noise_p: float = 0.0, seed: int = SEED, num_labels: int = 2,
          balanced: bool = False, supcon: float = 0.0, select_every: float = 0.0,
          select_human_weight: float = 3.0) -> dict:
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev, amp = _device()
    df = pd.read_parquet(data)
    ft, mon = df[df.role == "ft"].reset_index(drop=True), df[df.role == "monitor"]
    tok = AutoTokenizer.from_pretrained(base, revision=base_revision)
    model = multi_class_head(AutoModelForSequenceClassification.from_pretrained(
        base, revision=base_revision, dtype=torch.float32), num_labels).to(dev)
    micro = micro_batch or batch
    k = num_labels
    if supcon and micro != batch:
        raise ValueError("--supcon needs the whole batch at once (micro_batch = batch)")
    if balanced and batch % k:
        raise ValueError("--balanced needs batch divisible by the number of classes")
    pooled: list = []
    if supcon:
        model.classifier.register_forward_hook(lambda m, i, o: pooled.append(i[0]))
    steps_per_epoch = math.ceil(len(ft) / batch)
    total = max_steps or int(round(epochs * steps_per_epoch))
    # an anchored run is pulled to the start, not to zero
    opt = torch.optim.AdamW(param_groups(model, lr, llrd, freeze_layers), lr=lr,
                            weight_decay=0.0 if anchor else 0.01)
    start = {p: p.detach().clone() for p in model.parameters()} if anchor else {}
    origin = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    avg, n_avg = {}, 0
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    share = np.bincount(ft.label.values, minlength=k) / len(ft)
    assert (share > 0).all(), f"a class has no windows: {share}"
    cw = torch.tensor(1 / (k * share), dtype=torch.float32, device=dev)
    by_class = [np.flatnonzero(ft.label.values == c) for c in range(k)]

    def enc(texts):
        b = tok(list(texts), truncation=True, max_length=MAX_TOKENS, padding=True,
                return_tensors="pt")
        return {k: v.to(dev) for k, v in b.items() if k in ("input_ids", "attention_mask")}

    def evaluate(select: bool = False) -> dict:
        model.eval()
        logits = []
        with torch.no_grad(), torch.autocast(dev, dtype=amp, enabled=amp is not None):
            for i in range(0, len(mon), 64):
                lg = model(**enc(mon.text.values[i:i + 64])).logits.float()
                logits.append(ai_logit(lg).cpu().numpy())
        model.train()
        s = np.concatenate(logits)
        pooled.clear()
        y = mon.label.values >= k // 2
        out = {"monitor_auroc": float(roc_auc_score(y, s)), "monitor_n": int(len(mon))}
        if select:      # docs 17.2: AI-or-not loss, each human window counted select_human_weight times
            w = np.where(y, 1.0, select_human_weight)
            nll = np.where(y, np.logaddexp(0, -s), np.logaddexp(0, s))
            out["select_loss"] = float((w * nll).sum() / w.sum())
        return out

    log = {"device": dev, "amp": str(amp), "n_ft": int(len(ft)), "batch": batch, "lr": lr,
           "steps_total": total, "steps_per_epoch": steps_per_epoch, "crop_p": CROP_P,
           "crop_words": CROP_WORDS, "base": base, "base_revision": base_revision or "",
           "micro_batch": micro, "warmup": warmup, "anchor": anchor, "llrd": llrd,
           "freeze_layers": freeze_layers, "avg_from": avg_from, "noise_p": noise_p, "seed": seed,
           "num_labels": k, "class_share": share.round(4).tolist(), "balanced": balanced,
           "supcon": supcon, "select_every": select_every,
           "select_human_weight": select_human_weight, "history": []}
    sel_every = max(1, int(round(select_every * steps_per_epoch))) if select_every else 0
    best = {"loss": math.inf, "step": None, "state": None}

    def maybe_select() -> None:
        r = evaluate(select=True)
        log["history"].append({"step": step, "select": True, **r})
        print(f"[finetune] select {log['history'][-1]}", flush=True)
        if r["select_loss"] < best["loss"]:
            best.update(loss=r["select_loss"], step=step,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

    if not max_steps:
        log["history"].append({"step": 0, **evaluate()})
        print(f"[finetune] step 0 {log['history'][-1]}", flush=True)
    model.train()
    step, t0, seen, run_loss = 0, time.time(), 0, 0.0
    while step < total:
        order = rng.permutation(len(ft))
        for i in range(0, len(order), batch):
            if step >= total:
                break
            idx = (np.concatenate([rng.choice(c, batch // k) for c in by_class]) if balanced
                   else order[i:i + batch])
            texts = [_crop(t, rng) if rng.random() < CROP_P else t
                     for t in ft.text.values[idx]]
            if noise_p:
                texts = [add_noise(t, rng) if rng.random() < noise_p else t for t in texts]
            y = torch.tensor(ft.label.values[idx], dtype=torch.long, device=dev)

            def forward(part):
                with torch.autocast(dev, dtype=amp, enabled=amp is not None):
                    return model(**enc(part)).logits

            if supcon:
                import torch.nn.functional as F

                pooled.clear()
                lg = forward(texts).float()
                ce = F.cross_entropy(lg, y, weight=cw, reduction="sum") / cw[y].sum()
                sc = supcon_loss(pooled[-1], y)
                (ce + supcon * sc).backward()
                loss = ce.item() + supcon * sc.item()
                pooled.clear()
            else:
                loss = batch_backward(forward, texts, y, cw, micro)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if anchor:
                pull_to_start(opt, start, anchor)
            sched.step(); opt.zero_grad(set_to_none=True)
            if step + 1 > avg_from * total and (step + 1) % 10 == 0:
                n_avg += 1
                for k, v in model.state_dict().items():
                    v = v.detach().float()
                    avg[k] = v.clone() if n_avg == 1 else avg[k].add_(v - avg[k], alpha=1 / n_avg)
            if not math.isfinite(loss):
                raise FloatingPointError(f"loss {loss} at step {step}: run diverged, not saved")
            step += 1; seen += len(idx); run_loss += loss
            if step % log_every == 0 or step == total:
                if dev == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                rec = {"step": step, "loss": run_loss / log_every, "sec": round(dt, 1),
                       "win_per_s": round(seen / dt, 1), "sec_per_step": round(dt / step, 3)}
                run_loss = 0.0
                print(f"[finetune] {json.dumps(rec)}", flush=True)
                log["history"].append(rec)
            if sel_every and (step % sel_every == 0 or step == total):
                maybe_select()
            elif not max_steps and step % steps_per_epoch == 0:
                log["history"].append({"step": step, **evaluate()})
                print(f"[finetune] epoch end {log['history'][-1]}", flush=True)
    log["train_seconds"] = round(time.time() - t0, 1)
    if dev == "cuda":
        log["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    def distance() -> float:
        """Relative distance from the starting weights."""
        num = den = 0.0
        for k, v in model.state_dict().items():
            num += float((v.detach().cpu().float() - origin[k].float()).square().sum())
            den += float(origin[k].float().square().sum())
        return math.sqrt(num / den)

    log["distance"] = distance()
    if not max_steps:
        log["final"] = evaluate()
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        tok.save_pretrained(out)
        if n_avg:
            model.load_state_dict(avg)
            log["avg"] = {"n": n_avg, "distance": distance(), **evaluate()}
            model.save_pretrained(out / "avg", safe_serialization=True)
            tok.save_pretrained(out / "avg")
        if best["state"] is not None:     # the false-positive-weighted choice (docs 17.2)
            model.load_state_dict(best["state"])
            log["selected"] = {"step": best["step"], "select_loss": best["loss"]}
            model.save_pretrained(out / "sel", safe_serialization=True)
            tok.save_pretrained(out / "sel")
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"[finetune] done {json.dumps({k: v for k, v in log.items() if k != 'history'})}",
          flush=True)
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--dir", default="finetune", help="folder under DATASETS (finetune2: second run)")
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--max-steps", type=int)
    t.add_argument("--base", default=BASE)
    t.add_argument("--base-revision")
    t.add_argument("--micro-batch", type=int, default=0, help="0 = the whole batch at once")
    t.add_argument("--warmup", type=float, default=0.06)
    t.add_argument("--anchor", type=float, default=0.0)
    t.add_argument("--llrd", type=float, default=1.0)
    t.add_argument("--freeze-layers", type=int, default=0)
    t.add_argument("--avg-from", type=float, default=1.0)
    t.add_argument("--noise-p", type=float, default=0.0)
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--num-labels", type=int, default=2)
    t.add_argument("--balanced", action="store_true")
    t.add_argument("--supcon", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "export":
        from .paths import DATASETS
        export(DATASETS / a.dir / "ft_data.parquet")
    else:
        train(a.data, a.out, a.epochs, a.batch, a.lr, a.max_steps, base=a.base,
              base_revision=a.base_revision, micro_batch=a.micro_batch, warmup=a.warmup,
              anchor=a.anchor, llrd=a.llrd, freeze_layers=a.freeze_layers, avg_from=a.avg_from,
              noise_p=a.noise_p, seed=a.seed, num_labels=a.num_labels, balanced=a.balanced,
              supcon=a.supcon)
