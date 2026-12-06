"""Batch size vs latency for the GPT-2 feature detector (and optionally ModernBERT).

    MODELS_DIR="/Volumes/External SSD/_ai_data" \\
      .venv/bin/python scripts/bench_batch.py --device mps --model gpt2

Input: 32 windows of ~400 words cut from the repo's docs/*.md (≤ 512 tokens each).
Reports median wall time over `--repeats` runs (after one warm-up) per batch size,
ms per window, windows/s, and peak RSS of the process.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.calibration import Calibration  # noqa: E402
from app.infrastructure.detectors.encoder import EncoderDetector  # noqa: E402
from app.infrastructure.detectors.lm_features import LMFeaturesDetector  # noqa: E402
from app.infrastructure.models_repo import ModelRepository  # noqa: E402
from app.infrastructure.settings import get_settings  # noqa: E402


def windows(n: int = 32, words: int = 400) -> list[str]:
    docs = Path(__file__).resolve().parents[2] / "docs"
    toks = " ".join(p.read_text() for p in sorted(docs.glob("*.md"))).split()
    toks = toks * (1 + (n * 350 + words) // max(len(toks), 1))  # wrap if docs are short
    return [" ".join(toks[i * 350:i * 350 + words]) for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model", default="gpt2", choices=["gpt2", "modernbert"])
    ap.add_argument("--sizes", default="1,2,4,8,16,32")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    repo = ModelRepository(settings=get_settings())
    cls = LMFeaturesDetector if a.model == "gpt2" else EncoderDetector
    det = cls(repo, Calibration.default, device=a.device)
    t0 = time.perf_counter()
    det.load()
    load_s = time.perf_counter() - t0
    if not det.ready():
        sys.exit(f"model not ready: {det.state.status} {det.state.detail}")
    texts = windows()
    rows = []
    for bs in [int(x) for x in a.sizes.split(",")]:
        def run(bs: int = bs) -> None:
            for i in range(0, len(texts), bs):
                det.analyze_batch(texts[i:i + bs])
        run()  # warm-up (kernel compilation / shape caching)
        times = []
        for _ in range(a.repeats):
            t = time.perf_counter()
            run()
            times.append(time.perf_counter() - t)
        med = statistics.median(times)
        unit = 1024**3 if sys.platform == "darwin" else 1024**2  # bytes on macOS, KiB on Linux
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit
        rows.append({"batch": bs, "total_s": round(med, 3),
                     "ms_per_window": round(1000 * med / len(texts), 1),
                     "windows_per_s": round(len(texts) / med, 1), "peak_rss_gb": round(rss, 2)})
        print(json.dumps(rows[-1]), flush=True)
    print(json.dumps({"model": a.model, "device": det.state.detail, "load_s": round(load_s, 1),
                      "n_windows": len(texts), "rows": rows}))


if __name__ == "__main__":
    main()
