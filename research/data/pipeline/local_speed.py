"""Light local speed and memory test: ModernBERT base vs large on this Mac.

    python -m pipeline.local_speed                         # both sizes, MPS, batch 8
    python -m pipeline.local_speed --device cpu --windows 16
    python -m pipeline.local_speed --model-dir <folder>    # real weights (final check)

Speed and memory depend on the architecture, not on the weight values, so by default the
models are built from their published configs with random weights: nothing is downloaded and
the SSD is not needed. Each size runs in its own process, as the app would load it (fp16 on
MPS, fp32 on CPU, batch 8, 512-token windows). At most MAX_WINDOWS windows per size.

Reported: ms per window and windows/s (median of the batches after one warm-up batch), live
Metal tensors after a batch (about the weights) and the process's peak RSS, which on a Mac
covers CPU and GPU use together.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time

MAX_WINDOWS = 256
# the fields that differ between the two published configs (answerdotai/ModernBERT-{base,large})
SIZES = {
    "base": {"hidden_size": 768, "num_hidden_layers": 22, "num_attention_heads": 12,
             "intermediate_size": 1152},
    "large": {"hidden_size": 1024, "num_hidden_layers": 28, "num_attention_heads": 16,
              "intermediate_size": 2624},
}


def config(size: str):
    from transformers import ModernBertConfig

    return ModernBertConfig(vocab_size=50368, classifier_pooling="mean", num_labels=2,
                            **SIZES[size])


def measure(size: str, device: str, windows: int, batch: int, tokens: int,
            model_dir: str = "") -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification

    dtype = torch.float32 if device == "cpu" else torch.float16
    torch.manual_seed(0)
    if model_dir:
        m = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=dtype)
    else:
        m = AutoModelForSequenceClassification.from_config(config(size), dtype=dtype)
    m = m.to(device).eval()
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    ids = torch.randint(10, 50000, (batch, tokens), device=device)
    mask = torch.ones_like(ids)
    secs, peak = [], 0
    n = max(1, windows // batch)
    with torch.inference_mode():
        for i in range(n + 1):          # batch 0 is the warm-up
            sync()
            t = time.perf_counter()
            m(input_ids=ids, attention_mask=mask).logits.float().cpu()
            sync()
            if i:
                secs.append(time.perf_counter() - t)
            if device == "mps":   # live tensors; the driver's cached heaps hide the difference
                peak = max(peak, torch.mps.current_allocated_memory())
    s = statistics.median(secs)
    return {"size": model_dir or size, "device": device, "batch": batch, "tokens": tokens,
            "windows": n * batch, "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6, 1),
            "ms_per_window": round(1000 * s / batch, 1), "windows_per_s": round(batch / s, 1),
            "mps_tensors_gb": round(peak / 1e9, 2) if peak else None,
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="base,large")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--batch", type=int, default=8, help="8 = the app's batch size")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.windows > MAX_WINDOWS:
        raise SystemExit(f"light test only: at most {MAX_WINDOWS} windows per size")
    if a.child:
        print(json.dumps(measure(a.child, a.device, a.windows, a.batch, a.tokens, a.model_dir)))
        return
    for size in (["custom"] if a.model_dir else a.sizes.split(",")):
        r = subprocess.run([sys.executable, "-m", "pipeline.local_speed", "--child", size,
                            "--device", a.device, "--windows", str(a.windows), "--batch",
                            str(a.batch), "--tokens", str(a.tokens), "--model-dir", a.model_dir],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-2000:])
        print(r.stdout.strip().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
