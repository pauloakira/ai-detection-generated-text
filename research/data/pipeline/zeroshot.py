"""Zero-shot comparison: GPT-2 vs Qwen2.5-1.5B features and a Binoculars-style pair score.

    python -m pipeline.zeroshot <out.parquet> name=windows.json [name=windows.json ...]

Scores external documents (read-only JSON windows) and a fixed sample of reference windows,
each also cut to 60/120/200 words. Output has scores only, no text.
Binoculars (Hans et al. 2024): ppl of the performer (instruct) on the text divided by the
cross-entropy of performer log-probs under observer (base) probabilities; LOW = AI.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from .features import GPT2, _device
from .paths import HF_CACHE, MANIFESTS, WINDOWS, setup_hf_env
from .textnorm import MAX_TOKENS, normalise

LENGTHS = (60, 120, 200, 400)


def reference(seed: int = 7) -> pd.DataFrame:
    w = pd.read_parquet(WINDOWS / "windows.parquet")
    w = w[(w.attack == "none") & (w.n_words >= 200) & w.split.isin(["test", "unseen_gen"])]
    stem = {"pes2o:mathematics", "pes2o:physics", "pes2o:engineering", "pes2o:computer_science"}
    take = lambda d, n: d.sample(min(n, len(d)), random_state=seed)  # noqa: E731
    h = w[w.label == 0]
    parts = {"human:pes2o_stem": take(h[h.domain.isin(stem)], 100),
             "human:pes2o_other": take(h[(h.source == "pes2o") & ~h.domain.isin(stem)], 100),
             "human:theses_abs": take(h[h.source == "theses_fr"], 100),
             "human:drlx_academic": take(h[h.domain == "drlx:academic"], 100)}
    a = w[(w.label == 1) & (w.domain == "drlx:academic")]
    for g, d in a.groupby("generator"):
        parts[f"ai:drlx:{g}"] = take(d, 75)
    r = w[(w.label == 1) & (w.source == "raid") & w.generator.isin(["chatgpt", "gpt4"])]
    parts["ai:raid:chatgpt+gpt4"] = take(r, 75)
    return pd.concat([d.assign(group=k) for k, d in parts.items()])[["group", "win_id", "text"]]


def logprobs(m, ids):
    return torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)


def lm_stats(lp, labels):
    ll = lp.gather(-1, labels[:, None])[:, 0]
    rank = (lp > ll[:, None]).sum(-1).float() + 1
    p = lp.exp()
    mu = (p * lp).sum(-1)
    var = (p * lp.square()).sum(-1) - mu.square()
    return {"log_ppl": -ll.mean().item(), "log_rank": rank.log().mean().item(),
            "entropy": -mu.mean().item(),
            "crit": ((ll.sum() - mu.sum()) / var.sum().sqrt()).item()}


def main() -> None:
    setup_hf_env()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev, dt = _device()
    out = sys.argv[1]
    rows = []
    for r in reference().itertuples():
        words = r.text.split()
        for n in LENGTHS:
            if len(words) >= n:
                rows.append((r.group, r.win_id, n, " ".join(words[:n])))
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        for w in json.load(open(path)):
            rows.append((f"doc:{name}", str(w["i"]), w["words"], normalise(w["text"])))
    df = pd.DataFrame(rows, columns=["group", "id", "words", "text"])
    base = next((HF_CACHE / "hub/models--Qwen--Qwen2.5-1.5B/snapshots").iterdir())
    inst = json.loads((MANIFESTS / "downloads.json").read_text())["gen_qwen2.5-1.5b-instruct"]["local"]
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=dt).to(dev).eval()  # noqa: E731
    gt, gm = AutoTokenizer.from_pretrained(GPT2), load(GPT2)
    qt, qb, qi = AutoTokenizer.from_pretrained(base), load(base), load(inst)
    res = []
    with torch.inference_mode():
        for k, t in enumerate(df.text):
            g = torch.tensor([gt(t).input_ids[:MAX_TOKENS]], device=dev)
            d = {f"gpt2_{a}": b for a, b in lm_stats(logprobs(gm, g), g[0, 1:]).items()}
            q = torch.tensor([qt(t).input_ids[:MAX_TOKENS]], device=dev)
            lb, li = logprobs(qb, q), logprobs(qi, q)
            d |= {f"qwen_{a}": b for a, b in lm_stats(lb, q[0, 1:]).items()}
            ppl = -li.gather(-1, q[0, 1:, None]).mean()
            d["binoculars"] = (ppl / -(lb.exp() * li).sum(-1).mean()).item()
            res.append(d)
            if k % 200 == 0:
                print(f"[zeroshot] {k}/{len(df)}", flush=True)
    o = pd.concat([df.drop(columns="text"), pd.DataFrame(res)], axis=1)
    print("NaN rows:", int(o.isna().any(axis=1).sum()), "of", len(o))
    o.to_parquet(out, index=False)


if __name__ == "__main__":
    main()
