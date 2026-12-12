"""Run `pipeline.finetune train` on one rented GPU through Modal (billed to the Modal account).

    cd research/data
    FT_TIMEOUT_MIN=15 .venv/bin/modal run -m pipeline.finetune_modal --mode timing --max-usd 0.40
    FT_TIMEOUT_MIN=80 .venv/bin/modal run -m pipeline.finetune_modal --mode full --max-usd 1.60 \
        --base <hub id> --base-revision <commit> --lr 1e-5 --micro-batch 8 --name modernbert-large-ft

Defaults repeat the live model's recipe (pipeline.finetune.BASE, 2 epochs, batch 32, lr 2e-5).

What is uploaded: <SSD>/datasets/<data-dir>/ft_data.parquet only (split == "train" windows from
public corpora and our own generations; see pipeline.finetune.export). Nothing else from the
SSD, and nothing from documents scored with pipeline.diagnose, leaves the machine. The starting
checkpoint is downloaded from the Hub inside the container.

Weights go to staging, <SSD>/datasets/staging_models/<name>-<date>, unless --dest-dir says
otherwise; the app's <SSD>/models/ is never a default.

Billing guards: one GPU, a hard function timeout (FT_TIMEOUT_MIN, default 20 for timing and
120 for full), no retries, no warm containers (the app stops when the run returns), and nothing
starts if (timeout + start-up) x the container rate exceeds --max-usd. Data and weights pass
through the named volume VOLUME, deleted once every file is fetched; after a failure it is kept
so the weights are not lost.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import modal

from .bench.budget import gpu_rate

GPU = os.environ.get("FT_GPU", "L4")
MODE = "full" if "full" in sys.argv else "timing"
TIMEOUT_MIN = int(os.environ.get("FT_TIMEOUT_MIN", 120 if MODE == "full" else 20))
STARTUP_TIMEOUT_S = 300
VOLUME = os.environ.get("FT_VOLUME", "aidetect-ft-tmp")   # its own name per parallel run

app = modal.App("aidetect-modernbert-ft")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "pandas>=2.2", "pyarrow>=17",
                         "numpy>=1.26", "scikit-learn>=1.5", "safetensors")
         .env({"FT_VOLUME": VOLUME})
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_MIN * 60, retries=0,
              startup_timeout=STARTUP_TIMEOUT_S, volumes={"/vol": vol}, scaledown_window=2,
              max_containers=1)
def remote_train(mode: str, recipe: dict) -> dict:
    import subprocess

    from pipeline.finetune import train

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    extra = {"max_steps": 60, "log_every": 10} if mode == "timing" else {}
    log = train(Path("/vol/ft_data.parquet"), Path("/vol/out"), **recipe, **extra)
    vol.commit()
    return log


@app.local_entrypoint()
def main(max_usd: float, mode: str = "timing", data_dir: str = "finetune", dest_dir: str = "",
         name: str = "modernbert-ft", base: str = "", base_revision: str = "",
         lr: float = 2e-5, epochs: float = 2.0, batch: int = 32, micro_batch: int = 0,
         warmup: float = 0.06):
    """data_dir: folder under DATASETS with ft_data.parquet."""
    from .finetune import BASE
    from .paths import DATASETS

    ceiling = (TIMEOUT_MIN * 60 + STARTUP_TIMEOUT_S) * gpu_rate(GPU)
    print(f"[modal] {mode} on {GPU}: timeout {TIMEOUT_MIN} min, hard ceiling ${ceiling:.2f} "
          f"(max ${max_usd:.2f})", flush=True)
    if ceiling > max_usd:
        raise SystemExit("ceiling above --max-usd: nothing started (lower FT_TIMEOUT_MIN)")
    data = DATASETS / data_dir / "ft_data.parquet"
    if not data.exists():
        raise SystemExit(f"{data} not found: is the SSD mounted?")
    recipe = {"base": base or BASE, "base_revision": base_revision or None, "lr": lr,
              "epochs": epochs, "batch": batch, "micro_batch": micro_batch, "warmup": warmup}
    with vol.batch_upload(force=True) as up:
        up.put_file(str(data), "/ft_data.parquet")
    t0 = time.time()
    log = remote_train.remote(mode, recipe)
    wall = time.time() - t0
    print(f"[modal] {mode} on {GPU}: wall {wall:.0f}s, train {log.get('train_seconds')}s")
    root = Path(dest_dir) if dest_dir else DATASETS / "staging_models"
    dest = root / f"{name}-{'timing' if mode == 'timing' else time.strftime('%Y%m%d')}"
    dest.mkdir(parents=True, exist_ok=True)
    names = [Path(e.path).name for e in vol.listdir("/out")]
    if mode == "full" and "model.safetensors" not in names:
        raise SystemExit(f"no weights on the volume; {VOLUME} kept for inspection")
    for n in names:
        with open(dest / n, "wb") as f:
            vol.read_file_into_fileobj(f"/out/{n}", f)
        print(f"[modal] fetched {n} -> {dest}")
    (dest / "modal_run.json").write_text(
        json.dumps({"gpu": GPU, "mode": mode, "wall_seconds": round(wall, 1),
                    "timeout_min": TIMEOUT_MIN, "data_dir": data_dir, **recipe}, indent=2))
    modal.Volume.objects.delete(VOLUME, allow_missing=True)
