"""Benchmark a published calibration on RAID, MAGE and DetectRL on rented GPUs (Modal).

    cd research/data
    # 1) timing test: one GPU, --sample texts per benchmark; writes reports/bench_timing_<GPU>.json
    .venv/bin/modal run -m pipeline.bench.modal_app --mode timing --sample 2000 --max-usd 1
    # 2) full run: refuses unless the timing projection x 1.25 and the hard ceiling fit --max-usd
    .venv/bin/modal run -m pipeline.bench.modal_app --mode full --gpus 4 --max-usd 10
    # resume an interrupted full run (finished shards are skipped)
    .venv/bin/modal run -m pipeline.bench.modal_app --mode full --gpus 4 --max-usd 10 --run-id <id>

Other options: --calibration 2026.12.2, --gpu L4|A10|T4|L40S, --benches raid_test,raid_slice,
mage,detectrl, --raid-slice 100000, --fetch-scores (download per-text scores, no text, and the
RAID leaderboard file; default: reports only), --timing <path>.

What goes up from this Mac: the published calibration (calibration.json + classical_tfidf.joblib,
read-only copies), the fine-tuned ModernBERT folder it names (verified by sha256), and the
leak index (hashes of our windows, no text; pipeline.bench.leak build). Every benchmark is
downloaded inside Modal from its pinned source. What comes back: the report (json + md) and,
with --fetch-scores, per-text scores without text. Nothing is ever submitted to a leaderboard.

Spend guard (pipeline.bench.budget): --max-usd is required. Every Modal call has a hard timeout
(prepare 45 min on 4 CPUs; each shard its own timeout; model load 10 min), and the launcher
refuses to start unless shards x timeout x price + prepare + model loads fits --max-usd. The full
run also needs the timing test's throughput on the same GPU type and refuses if the projection
x 1.25 exceeds --max-usd. While running it adds up measured seconds and stops submitting when
the measured spend plus the ceiling of the shards still running would pass --max-usd.
Data and weights stay in the volume VOLUME between runs (so a run can resume);
`modal volume delete aidetect-bench` removes it.
"""

import datetime as dt
import json
import os
import time
from pathlib import Path

import modal

from . import budget as B

APP, VOLUME = "aidetect-bench", "aidetect-bench"
DEFAULT_BENCHES = "raid_test,raid_slice,mage,detectrl"
ENV = {"HF_HOME": "/vol/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"}
ROOT = Path("/vol")

app = modal.App(APP)
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "scikit-learn==1.9.1",
                         "pandas>=2.2", "pyarrow>=17", "numpy>=1.26", "huggingface_hub>=0.26",
                         "joblib>=1.4", "safetensors", "scipy>=1.13")
         .env(ENV)
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)


def _cal_dir(version: str) -> Path:
    return ROOT / "assets" / "calibration" / version


# ----------------------------------------------------------------------------- remote: prepare
@app.function(image=image, cpu=B.PREP_CPU, memory=B.PREP_MEM_GIB * 1024,
              timeout=B.PREP_TIMEOUT_S, retries=0, volumes={str(ROOT): vol}, max_containers=1)
def prepare(benches: list[str], sample: int | None, raid_slice: int, tag: str,
            cal_version: str, raid_files: int = 10) -> dict:
    """Download + load each benchmark, flag overlaps, save /vol/data/<tag>/<bench>.parquet with a
    unique-text index `uix` (first-appearance order) and windows per unique text."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    from .budget import n_windows
    from .run import prepare as prep
    from ..textnorm import normalise

    vol.reload()
    cal = json.loads((_cal_dir(cal_version) / "calibration.json").read_text())
    g = cal["detectors"]["lm_features_gpt2"]
    snapshot_download(g["model"], revision=g.get("revision") or None)   # once, before GPUs start
    leak = ROOT / "assets" / "leak_index.npz"
    out = {}
    for b in benches:
        p = ROOT / "data" / tag / f"{b}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["uix", "n_win"])
        else:
            n = sample or (raid_slice if b == "raid_slice" else None)
            d = prep(b, ROOT / "cache", n, leak if leak.exists() else None, raid_files=raid_files)
            d["uix"] = pd.factorize(d.text)[0]
            first = d.drop_duplicates("uix").set_index("uix")
            nw = first.text.map(lambda t: n_windows(len(normalise(t).split())))
            d["n_win"] = d.uix.map(nw)
            p.parent.mkdir(parents=True, exist_ok=True)
            d.to_parquet(p, index=False)
            vol.commit()
        u = d.drop_duplicates("uix").sort_values("uix")
        out[b] = {"rows": int(len(d)), "unique": int(len(u)),
                  "windows_per_text": [int(x) for x in u.n_win]}
    return out


# ----------------------------------------------------------------------------- remote: score
@app.cls(image=image, gpu="L4", cpu=B.GPU_CPU, memory=B.GPU_MEM_GIB * 1024,
         timeout=B.MAX_SHARD_S, startup_timeout=B.STARTUP_TIMEOUT_S, retries=0,
         volumes={str(ROOT): vol}, scaledown_window=2)
class Scorer:
    cal_version: str = modal.parameter()

    @modal.enter()
    def load(self):
        from .score import Calibration, ModelFeatures

        t0 = time.time()
        vol.reload()
        self.cal = Calibration(_cal_dir(self.cal_version))
        self.feats = ModelFeatures(self.cal, ROOT / "assets")
        self.load_s = time.time() - t0
        self.task = os.environ.get("MODAL_TASK_ID", "")

    @modal.method()
    def score(self, shard: dict) -> dict:
        import pandas as pd

        from .run import save_part
        from .score import score_texts

        t0 = time.time()
        run_dir = ROOT / "runs" / shard["run_id"]
        part = run_dir / "scores" / shard["bench"] / f"part-{shard['index']:04d}.parquet"
        base = {"bench": shard["bench"], "index": shard["index"], "task": self.task,
                "load_s": self.load_s}
        if part.exists() and pd.read_parquet(part, columns=["done"]).done.all():
            return {**base, "skipped": True, "seconds": time.time() - t0, "windows": 0}
        d = pd.read_parquet(ROOT / "data" / shard["tag"] / f"{shard['bench']}.parquet")
        d = d[(d.uix >= shard["start"]) & (d.uix < shard["stop"])]
        s = score_texts(d.drop(columns=["uix", "n_win", "text_sha1"]), self.cal, self.feats,
                        deadline=t0 + shard["deadline_s"], log=lambda m: None)
        save_part(s, run_dir, shard["bench"], shard["index"])
        vol.commit()
        sec = time.time() - t0
        win = int(d.drop_duplicates("uix").n_win.sum())
        return {**base, "skipped": False, "seconds": sec, "windows": win,
                "windows_per_s": win / max(sec, 1e-9), "done": bool(s.done.all())}


# ----------------------------------------------------------------------------- remote: report
@app.function(image=image, cpu=2, memory=8192, timeout=20 * 60, retries=0,
              volumes={str(ROOT): vol}, max_containers=1)
def make_report(run_id: str, cal_version: str) -> dict:
    from .run import report
    from .score import Calibration

    vol.reload()
    run_dir = ROOT / "runs" / run_id
    j, m = report(run_dir, Calibration(_cal_dir(cal_version)), out_dir=run_dir / "report")
    vol.commit()
    return {"json": j.read_text(), "md": m.read_text()}


# ----------------------------------------------------------------------------- local side
def _upload_assets(cal_version: str) -> dict:
    """Copy the published calibration, its fine-tuned weights and the leak index into the volume
    (skipped when the volume already holds the same sha256). Reads the SSD; never writes it."""
    from ..paths import PUBLISHED, SSD
    from .score import sha256_file

    src = PUBLISHED / cal_version
    if not (src / "calibration.json").exists():
        raise SystemExit(f"{src}/calibration.json not found (is the SSD mounted?)")
    cal = json.loads((src / "calibration.json").read_text())
    files = {f"/assets/calibration/{cal_version}/calibration.json": src / "calibration.json",
             f"/assets/calibration/{cal_version}/{cal['detectors']['classical_tfidf']['joblib_path']}":
                 src / cal["detectors"]["classical_tfidf"]["joblib_path"]}
    m = cal["detectors"]["modernbert"]
    if m.get("model_sha256"):
        folder = SSD / m["model"]
        got = sha256_file(folder / "model.safetensors")
        if got != m["model_sha256"]:
            raise SystemExit(f"{folder}/model.safetensors sha256 does not match the calibration")
        for f in folder.iterdir():
            if f.name in ("train_log.json", "modal_run.json") or f.is_dir():
                continue
            files[f"/assets/{m['model']}/{f.name}"] = f
    leak = SSD / "bench" / "leak_index.npz"
    if leak.exists():
        files["/assets/leak_index.npz"] = leak
    else:
        print("[bench] no leak index (run: python -m pipeline.bench.leak build); overlaps unchecked")
    have = {}
    try:
        have = json.loads(b"".join(vol.read_file("/assets/manifest.json")))
    except Exception:  # noqa: BLE001 — first run: no manifest yet
        pass
    want = {k: sha256_file(v) for k, v in files.items()}
    todo = {k: v for k, v in files.items() if have.get(k) != want[k]}
    if todo:
        with vol.batch_upload(force=True) as up:
            for k, v in todo.items():
                up.put_file(str(v), k)
            import io
            up.put_file(io.BytesIO(json.dumps(want, indent=1).encode()), "/assets/manifest.json")
    print(f"[bench] assets: {len(todo)} uploaded, {len(files) - len(todo)} already in the volume")
    return {"leak_index": leak.exists()}


def _static_check(benches: list[str], sample: int, raid_slice: int, timing: dict | None,
                  gpu: str, max_usd: float) -> None:
    """Refuse a full run before anything starts if the documented sizes already exceed the cap."""
    if timing is None:
        return
    win = {k: v for k, v in STATIC_WINDOWS.items() if k in benches}
    if "raid_slice" in win:
        win["raid_slice"] = int(raid_slice * STATIC_WINDOWS["raid_slice"] / 100_000)
    proj = B.prep_cap_usd() + (sum(win.values()) / timing["windows_per_s"]) * B.gpu_rate(gpu)
    if proj * B.SAFETY > max_usd:
        raise SystemExit(f"[bench] refused: about {sum(win.values())} windows at "
                         f"{timing['windows_per_s']:.0f}/s project ${proj:.2f} x {B.SAFETY} > "
                         f"--max-usd {max_usd}")


# windows per benchmark measured on the pinned files (docs/research-benchmarks.md); raid_slice
# is per 100,000 texts and assumes RAID test's windows-per-text ratio
STATIC_WINDOWS = {"raid_test": 628_530, "raid_slice": 94_000, "mage": 73_410, "detectrl": 48_718}


@app.local_entrypoint()
def main(mode: str = "timing", max_usd: float = 0.0, sample: int = 0, gpus: int = 4,
         gpu: str = "L4", calibration: str = "2026.12.2", benches: str = DEFAULT_BENCHES,
         raid_slice: int = 100_000, run_id: str = "", timing: str = "",
         fetch_scores: bool = False):
    from ..paths import REPORTS, SSD

    bl = [b.strip() for b in benches.split(",") if b.strip()]
    if gpu not in B.GPU_PRICE:
        raise SystemExit(f"--gpu must be one of {sorted(B.GPU_PRICE)}")
    try:
        B._check_max(max_usd)
    except B.BudgetError as e:
        raise SystemExit(f"[bench] refused: {e}") from None
    timing_path = Path(timing) if timing else REPORTS / f"bench_timing_{gpu}.json"

    if mode == "timing":
        if not sample:
            raise SystemExit("--mode timing needs --sample N (texts per benchmark)")
        plan = B.plan_timing(gpu, max_usd)
        tag = f"sample{sample}"
        run_id = run_id or f"timing-{gpu}-{calibration}-{dt.datetime.now():%Y%m%d-%H%M}"
    elif mode == "full":
        if not timing_path.exists():
            raise SystemExit(f"[bench] refused: no timing test at {timing_path}; run --mode timing")
        tdata = json.loads(timing_path.read_text())
        _static_check(bl, sample, raid_slice, tdata, gpu, max_usd)
        tag = f"full-rs{raid_slice}"
        run_id = run_id or f"full-{gpu}-{calibration}-{dt.datetime.now():%Y%m%d-%H%M}"
    else:
        raise SystemExit("--mode must be timing or full")

    print(f"[bench] run {run_id}: {mode} on {gpu}, max ${max_usd}")
    assets = _upload_assets(calibration)
    t0 = time.time()
    stats = prepare.remote(bl, sample or None, raid_slice, tag, calibration,
                           raid_files=1 if mode == "timing" else 10)
    prep_usd = (time.time() - t0) * (B.PREP_CPU * B.CPU_PRICE + B.PREP_MEM_GIB * B.MEM_PRICE)
    wins = {b: s["windows_per_text"] for b, s in stats.items()}
    for b, s in stats.items():
        print(f"[bench] {b}: {s['rows']} rows, {s['unique']} unique texts, "
              f"{sum(s['windows_per_text'])} windows")

    if mode == "timing":
        # one shard per bench, one container; the planner's ceiling already fits --max-usd
        shards = [B.Shard(b, 0, 0, len(w), sum(w)) for b, w in wins.items()]
        cls = Scorer.with_options(gpu=gpu, timeout=plan.shard_timeout_s, max_containers=1,
                                  volumes={str(ROOT): vol})
    else:
        try:
            plan = B.plan_full(wins, tdata, gpu, gpus, max_usd, prep_spent_usd=prep_usd)
        except B.BudgetError as e:
            raise SystemExit(f"[bench] refused after prepare (${prep_usd:.2f} spent): {e}") from None
        shards = plan.shards
        cls = Scorer.with_options(gpu=gpu, timeout=plan.shard_timeout_s,
                                  max_containers=plan.gpus, volumes={str(ROOT): vol})
    print(f"[bench] {plan.summary() if mode == 'full' else f'timing ceiling ${plan.ceiling_usd:.2f}'}")

    _write_meta(run_id, mode, calibration, gpu, sample, raid_slice, stats, plan, assets)
    spend = B.RunningSpend(plan, max_usd, prep_usd)
    inputs = [{"run_id": run_id, "tag": tag, "bench": s.bench, "index": s.index, "start": s.start,
               "stop": s.stop, "deadline_s": max(60, plan.shard_timeout_s - 60)} for s in shards]
    results, seen_tasks, stopped = [], set(), False
    remaining = len(inputs)
    for r in cls(cal_version=calibration).score.map(inputs, order_outputs=False,
                                                    return_exceptions=True):
        remaining -= 1
        if isinstance(r, Exception):
            print(f"[bench] shard failed: {r!r}")
            spend.add(plan.shard_timeout_s)   # unknown duration: count the worst case
            continue
        if r["task"] not in seen_tasks:
            seen_tasks.add(r["task"])
            spend.add(r["load_s"])
        spend.add(r["seconds"])
        results.append(r)
        print(f"[bench] {r['bench']}#{r['index']}: {r['windows']} windows in {r['seconds']:.0f}s"
              f"{' (skipped)' if r['skipped'] else ''}; spent ~${spend.spent:.2f}")
        if remaining and not spend.may_continue(min(plan.gpus, remaining)):
            print(f"[bench] budget guard: stopping (spent ~${spend.spent:.2f} of ${max_usd}); "
                  f"resume with --run-id {run_id}")
            stopped = True
            break
    if stopped:
        return
    if mode == "timing":
        _write_timing(timing_path, gpu, results, stats)
    rep = make_report.remote(run_id, calibration)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"bench_{run_id}.json").write_text(rep["json"])
    (REPORTS / f"bench_{run_id}.md").write_text(rep["md"])
    print(f"[bench] report -> {REPORTS / f'bench_{run_id}.md'}; spent ~${spend.spent:.2f} "
          "(check `modal billing` for the metered figure)")
    if fetch_scores:
        _fetch(run_id, SSD / "bench" / "runs" / run_id)


def _write_meta(run_id, mode, calibration, gpu, sample, raid_slice, stats, plan, assets) -> None:
    import io

    meta = {"run_id": run_id, "mode": mode, "calibration": calibration, "gpu": gpu,
            "sample_per_bench": sample or None, "raid_slice": raid_slice,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "rows": {b: s["rows"] for b, s in stats.items()},
            "unique_texts": {b: s["unique"] for b, s in stats.items()},
            "windows": {b: sum(s["windows_per_text"]) for b, s in stats.items()},
            "ceiling_usd": plan.ceiling_usd, "projected_usd": plan.projected_usd,
            "shard_timeout_s": plan.shard_timeout_s, "leak_index": assets["leak_index"]}
    from . import data
    meta["sources"] = data.provenance()
    # thresholds and model ids are filled in by make_report from the calibration itself
    cal = json.loads(b"".join(vol.read_file(f"/assets/calibration/{calibration}/calibration.json")))
    meta["thresholds_ours"] = {str(round(o["target_fpr"], 4)): o["threshold"]
                               for o in cal["operating_points"]}
    with vol.batch_upload(force=True) as up:
        up.put_file(io.BytesIO(json.dumps(meta, indent=2, default=str).encode()),
                    f"/runs/{run_id}/meta.json")


def _write_timing(path: Path, gpu: str, results: list[dict], stats: dict) -> None:
    done = [r for r in results if not r["skipped"]]
    sec = sum(r["seconds"] for r in done)
    win = sum(r["windows"] for r in done)
    t = {"gpu": gpu, "windows_per_s": win / max(sec, 1e-9), "load_s": max(r["load_s"] for r in results),
         "windows": win, "seconds": round(sec, 1),
         "by_bench": {r["bench"]: {"windows": r["windows"], "seconds": round(r["seconds"], 1),
                                   "windows_per_s": round(r.get("windows_per_s", 0), 1)}
                      for r in done},
         "measured": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(t, indent=2))
    print(f"[bench] timing: {t['windows_per_s']:.1f} windows/s, load {t['load_s']:.0f}s -> {path}")


def _fetch(run_id: str, dest: Path) -> None:
    """Per-text scores (no text) and the RAID leaderboard file, if any; never submitted."""
    n = 0
    for e in vol.listdir(f"/runs/{run_id}", recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        out = dest / Path(e.path.lstrip("/")).relative_to(f"runs/{run_id}")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            vol.read_file_into_fileobj(e.path, f)
        n += 1
    print(f"[bench] fetched {n} files -> {dest}")
