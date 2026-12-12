"""Per-window features (pipeline.features) on rented L4 GPUs through Modal, so the Mac stays cool.

    cd research/data
    .venv/bin/modal run -m pipeline.features_modal --which modernbert_ft2 --model-dir <dir> --max-usd 1.0
    .venv/bin/modal run -m pipeline.features_modal --which gpt2 --only-missing --max-usd 0.3

Uploads only (win_id, text) of the windows still to score (public corpora and our own
generations; the thesis and the notes are never in windows.parquet), and for a fine-tuned
model its weights. Each shard runs pipeline.features.run on one L4; parts come back to
FEATURES/<which>/ under new part numbers.

    # a larger model: its own feature name, and its throughput so the shard timeout fits
    .venv/bin/modal run -m pipeline.features_modal --which modernbert_large --model-dir <dir> \\
        --extra-human --windows-per-s 40 --max-usd 2

--extra-human adds pipeline.broad_human's windows, which every new model must score itself.

Billing guard: shards x shard timeout x the L4 container rate (+ start-up) must be <= --max-usd,
or nothing starts. The shard timeout is SHARD_TIMEOUT_S, or 2 x the projection + 120 s with
--windows-per-s. No retries, no warm containers; the volume is deleted at the end.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import modal

from .bench.budget import gpu_rate

GPU = "L4"
SHARD_TIMEOUT_S = 420      # measured: 25,000 windows in <= 220 s (ModernBERT), 9,234 GPT-2 in 153 s
STARTUP_TIMEOUT_S = 300
VOLUME = "aidetect-features-tmp"

app = modal.App("aidetect-features")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "pandas>=2.2", "pyarrow>=17",
                         "numpy>=1.26", "safetensors")
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=SHARD_TIMEOUT_S, retries=0, volumes={"/vol": vol},
              scaledown_window=2, max_containers=4, startup_timeout=STARTUP_TIMEOUT_S)
def score_shard(which: str, shard: int, has_model: bool) -> dict:
    import shutil

    root = Path(f"/tmp/root{shard}")
    os.environ["AIDETECT_DATA_ROOT"] = str(root)
    os.environ["HF_HUB_OFFLINE"] = "0"          # GPT-2 / tokenizer come from the Hub here
    os.environ["HF_HOME"] = "/tmp/hf"
    if has_model:
        os.environ["AIDETECT_FT_MODEL"] = "/vol/model"
    (root / "datasets" / "windows").mkdir(parents=True, exist_ok=True)
    vol.reload()
    shutil.copy(f"/vol/in/shard-{shard:03d}.parquet",
                root / "datasets" / "windows" / "windows.parquet")
    import importlib

    from pipeline import paths
    importlib.reload(paths)
    from pipeline import features
    importlib.reload(features)
    t0 = time.time()
    import torch
    assert torch.cuda.is_available(), "no GPU in the container"
    features.run(which, batch_tokens=8192 if which == "gpt2" else 32768)
    out = Path(f"/vol/out/{which}")
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted((root / "datasets" / "features" / which).glob("part-*.parquet"))
    assert parts, "features.run wrote no parts"
    for i, p in enumerate(parts):
        shutil.copy(p, out / f"shard{shard:03d}-{i:03d}.parquet")
    vol.commit()
    return {"shard": shard, "seconds": time.time() - t0, "parts": len(parts)}


@app.local_entrypoint()
def main(which: str, max_usd: float, model_dir: str = "", only_missing: bool = False,
         shard_windows: int = 30000, win_ids: str = "", extra_human: bool = False,
         windows_per_s: float = 0.0, windows_file: str = "windows.parquet"):
    import pandas as pd

    from .paths import FEATURES, WINDOWS

    win = pd.read_parquet(WINDOWS / windows_file, columns=["win_id", "text"])
    if extra_human:
        from .broad_human import OUT as XH
        win = pd.concat([win, pd.read_parquet(XH, columns=["win_id", "text"])],
                        ignore_index=True).drop_duplicates("win_id")
    if win_ids:
        win = win[win.win_id.isin(pd.read_parquet(win_ids).win_id)]
    if only_missing and (FEATURES / which).exists():
        from .features import load
        win = win[~win.win_id.isin(load(which).win_id)]
    n = len(win)
    shards = max(1, -(-n // shard_windows))
    timeout = (int(2 * min(n, shard_windows) / windows_per_s + 120) if windows_per_s else
               SHARD_TIMEOUT_S)
    ceiling = shards * (timeout + STARTUP_TIMEOUT_S) * gpu_rate(GPU)
    print(f"[features_modal] {which}: {n} windows in {shards} shards (timeout {timeout}s); hard ceiling "
          f"${ceiling:.2f} (max ${max_usd:.2f})", flush=True)
    if ceiling > max_usd:
        raise SystemExit("ceiling above --max-usd: nothing started")
    if n == 0:
        return
    with vol.batch_upload(force=True) as up:
        for s in range(shards):
            part = win.iloc[s * shard_windows:(s + 1) * shard_windows]
            tmp = Path(f"/tmp/aidetect-shard-{s:03d}.parquet")
            part.to_parquet(tmp, index=False)
            up.put_file(str(tmp), f"/in/shard-{s:03d}.parquet")
        if model_dir:
            for f in Path(model_dir).iterdir():
                if f.suffix in (".json", ".safetensors"):
                    up.put_file(str(f), f"/model/{f.name}")
    t0 = time.time()
    res = list(score_shard.with_options(timeout=timeout).map([which] * shards, range(shards), [bool(model_dir)] * shards))
    gpu_s = sum(r["seconds"] for r in res)
    print(f"[features_modal] done: wall {time.time() - t0:.0f}s, scoring {gpu_s:.0f}s "
          f"(~${gpu_s * gpu_rate(GPU):.2f} + start-up)", flush=True)
    dest = FEATURES / which
    dest.mkdir(parents=True, exist_ok=True)
    k = len(list(dest.glob("part-*.parquet")))
    entries = sorted(vol.listdir(f"/out/{which}"), key=lambda e: e.path)
    if len(entries) != sum(r["parts"] for r in res):
        raise SystemExit(f"expected {sum(r['parts'] for r in res)} parts, volume has "
                         f"{len(entries)}; volume {VOLUME} kept for inspection")
    for e in entries:
        with open(dest / f"part-{k:04d}.parquet", "wb") as f:
            vol.read_file_into_fileobj(e.path, f)
        k += 1
    print(f"[features_modal] fetched {len(entries)} parts into {dest}", flush=True)
    modal.Volume.objects.delete(VOLUME, allow_missing=True)
