"""Run `pipeline.finetune train` on one rented GPU through Modal (billed to the Modal account).

    cd research/data
    FT_GPU=L4 .venv/bin/modal run -m pipeline.finetune_modal --mode timing   # 60 steps, no weights
    FT_GPU=L4 .venv/bin/modal run -m pipeline.finetune_modal --mode full     # 2 epochs -> <SSD>/models/

What is uploaded: <SSD>/datasets/finetune/ft_data.parquet only (split == "train" windows from
public corpora and our own generations; see pipeline.finetune.export). Nothing else from the
SSD, and nothing from documents scored with pipeline.diagnose, leaves the machine.

Billing guards: one GPU, a hard function timeout (FT_TIMEOUT_MIN, default 20 for timing and
120 for full), no retries, no warm containers (the app stops when the run returns). Data and
weights pass through the named volume VOLUME, which this script deletes at the end;
`modal app list` / `modal volume list` confirm nothing is left.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import modal

GPU = os.environ.get("FT_GPU", "L4")
MODE = "full" if "full" in sys.argv else "timing"
TIMEOUT_MIN = int(os.environ.get("FT_TIMEOUT_MIN", 120 if MODE == "full" else 20))
VOLUME = "aidetect-ft-tmp"

app = modal.App("aidetect-modernbert-ft")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "pandas>=2.2", "pyarrow>=17",
                         "numpy>=1.26", "scikit-learn>=1.5", "safetensors")
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_MIN * 60, retries=0,
              volumes={"/vol": vol}, scaledown_window=2, max_containers=1)
def remote_train(mode: str) -> dict:
    import subprocess

    from pipeline.finetune import train

    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    out = Path("/vol/out")
    if mode == "timing":
        log = train(Path("/vol/ft_data.parquet"), out, batch=32, max_steps=60, log_every=10)
    else:
        log = train(Path("/vol/ft_data.parquet"), out, epochs=2.0, batch=32)
    vol.commit()
    return log


@app.local_entrypoint()
def main(mode: str = "timing", data_dir: str = "finetune", dest_dir: str = ""):
    """data_dir: folder under DATASETS with ft_data.parquet. dest_dir: where the weights go
    (default <SSD>/models/..., the app's path; the second fine-tune passes a staging folder)."""
    from .paths import DATASETS, SSD

    data = DATASETS / data_dir / "ft_data.parquet"
    with vol.batch_upload(force=True) as up:
        up.put_file(str(data), "/ft_data.parquet")
    t0 = time.time()
    log = remote_train.remote(mode)
    wall = time.time() - t0
    print(f"[modal] {mode} on {GPU}: wall {wall:.0f}s, train {log.get('train_seconds')}s")
    root = Path(dest_dir) if dest_dir else SSD / "models"
    dest = root / ("modernbert-ft-timing" if mode == "timing" else
                   f"modernbert-ft-{time.strftime('%Y%m%d')}")
    dest.mkdir(parents=True, exist_ok=True)
    for e in vol.listdir("/out"):
        name = Path(e.path).name
        with open(dest / name, "wb") as f:
            vol.read_file_into_fileobj(e.path, f)
        print(f"[modal] fetched {name} -> {dest}")
    (dest / "modal_run.json").write_text(
        __import__("json").dumps({"gpu": GPU, "mode": mode, "wall_seconds": round(wall, 1),
                                  "timeout_min": TIMEOUT_MIN}, indent=2))
