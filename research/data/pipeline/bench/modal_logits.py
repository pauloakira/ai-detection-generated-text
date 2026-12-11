"""Per-window ModernBERT logits for the benchmarks on Modal (the GPU half of pipeline.bench.logits).

    cd research/data
    .venv/bin/modal run -m pipeline.bench.modal_logits --benches mage,raid_slice --max-usd 3
    # then copy the parts to the SSD (no text in them):
    .venv/bin/modal run -m pipeline.bench.modal_logits --fetch

Reuses the aidetect-bench volume: the benchmark texts prepared by the full run
(/vol/data/<tag>/<bench>.parquet, tag full-rs100000) and the fine-tuned ModernBERT named by the
2026.12.2 calibration (/vol/assets). Nothing new is uploaded. Each shard scores a range of
unique texts with ModernBERT only (no GPT-2) plus the heuristic baseline and writes
/vol/window_logits/<bench>/part-*.parquet: text_sha1, win_ix, n_words, logit, heuristic,
heuristic_weight, the same columns as pipeline.bench.logits writes locally.

Spend guard: as modal_app (pipeline.bench.budget.plan_full), with the throughput of the full
benchmark run (GPT-2 + ModernBERT, 61.5 windows/s on L4) as a deliberately slow estimate, so the
shard timeouts and the hard ceiling are generous and must still fit --max-usd.
"""

import json
import os
import time
from pathlib import Path

import modal

from . import budget as B
from .modal_app import ROOT, _cal_dir, image, vol

app = modal.App("aidetect-bench-logits")
TAG = "full-rs100000"
CAL = "2026.12.2"           # only for the weights' path + sha256; no thresholds are used
SLOW_TIMING = {"gpu": "L4", "windows_per_s": 61.5, "load_s": 60}
OUT = "/window_logits"


def _run() -> dict:
    """Which calibration (weights) and output folder this run uses: /vol/assets/logits_run.json,
    written by main(--cal ...); absent = the original 2026.12.2 run."""
    p = ROOT / "assets" / "logits_run.json"
    return json.loads(p.read_text()) if p.exists() else {"cal": CAL, "out": OUT}


@app.function(image=image, cpu=2, memory=8192, timeout=15 * 60, retries=0,
              volumes={str(ROOT): vol}, max_containers=1)
def windows_per_text(benches: list[str], scoped: bool = False) -> dict:
    """Windows per unique text, in uix order. scoped: only the texts listed in
    /vol/assets/scope.parquet (bench, text_sha1); then also returns their uix, since the shard
    ranges index this list rather than uix."""
    import pandas as pd

    vol.reload()
    out, uixs = {}, {}
    sc = pd.read_parquet(ROOT / "assets" / "scope.parquet") if scoped else None
    for b in benches:
        d = pd.read_parquet(ROOT / "data" / TAG / f"{b}.parquet",
                            columns=["uix", "n_win", "text_sha1"])
        if scoped:
            d = d[d.text_sha1.isin(set(sc.text_sha1[sc.bench == b]))]
        u = d.drop_duplicates("uix").sort_values("uix")
        out[b] = [int(x) for x in u.n_win]
        uixs[b] = [int(x) for x in u.uix]
    return {"n_win": out, "uix": uixs} if scoped else out


@app.cls(image=image, gpu="L4", cpu=B.GPU_CPU, memory=B.GPU_MEM_GIB * 1024,
         timeout=B.MAX_SHARD_S, startup_timeout=B.STARTUP_TIMEOUT_S, retries=0,
         volumes={str(ROOT): vol}, scaledown_window=2)
class LogitScorer:
    @modal.enter()
    def load(self):
        from .score import Calibration, ModelFeatures

        t0 = time.time()
        vol.reload()
        self.feats = ModelFeatures(Calibration(_cal_dir(_run()["cal"])), ROOT / "assets",
                                   gpt2=False)
        self.load_s = time.time() - t0
        self.task = os.environ.get("MODAL_TASK_ID", "")

    @modal.method()
    def score(self, shard: dict) -> dict:
        import numpy as np
        import pandas as pd

        from ..heuristic import heuristic
        from .score import split_windows

        t0 = time.time()
        base = {"bench": shard["bench"], "index": shard["index"], "task": self.task,
                "load_s": self.load_s}
        out = ROOT / _run()["out"].lstrip("/") / shard["bench"] / f"part-{shard['index']:04d}.parquet"
        if out.exists():
            return {**base, "skipped": True, "seconds": time.time() - t0, "windows": 0}
        d = pd.read_parquet(ROOT / "data" / TAG / f"{shard['bench']}.parquet",
                            columns=["uix", "text_sha1", "text"])
        if "uixs" in shard:   # scoped run: start/stop index the scoped text list
            u = d[d.uix.isin(set(shard["uixs"]))].drop_duplicates("uix")
        else:
            u = d[(d.uix >= shard["start"]) & (d.uix < shard["stop"])].drop_duplicates("uix")
        u = u.sort_values("uix").reset_index(drop=True)
        w = split_windows(u.text)
        w["text_sha1"] = u.text_sha1.values[w.tix.values]
        w["win_ix"] = w.groupby("tix").cumcount()
        logit = self.feats(w.text.tolist())["logit"].values
        h = np.array([heuristic(t) for t in w.text.values]).reshape(-1, 2)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text_sha1": w.text_sha1.values, "win_ix": w.win_ix.values,
                      "n_words": w.n_words.values, "logit": logit, "heuristic": h[:, 0],
                      "heuristic_weight": h[:, 1]}).to_parquet(out, index=False)
        vol.commit()
        sec = time.time() - t0
        return {**base, "skipped": False, "seconds": sec, "windows": int(len(w)),
                "windows_per_s": len(w) / max(sec, 1e-9)}


@app.local_entrypoint()
def main(benches: str = "mage,raid_slice", max_usd: float = 0.0, gpus: int = 4,
         shard_windows: int = 20000, fetch: bool = False, dest: str = "", cal: str = "",
         cal_dir: str = "", model_dir: str = "", out: str = "", windows_per_s: float = 0.0,
         scope: str = ""):
    """--cal/--cal-dir/--model-dir/--out: score with another calibration's weights (e.g. a
    staged second fine-tune). Uploads that calibration.json and the weights (our own model)
    to /vol/assets at the path the calibration names, and writes parts under --out.
    --windows-per-s: throughput for the projection and shard timeouts instead of the slow
    default (the 2026.12.8 ModernBERT-only run measured 108-200, 147 overall, on L4).
    --scope: parquet of (bench, text_sha1) to score instead of whole benchmarks."""
    global OUT
    if out:
        OUT = out
    if fetch:
        _fetch(Path(dest) if dest else None)
        return
    if cal:
        c = json.loads((Path(cal_dir) / "calibration.json").read_text())
        rel = c["detectors"]["modernbert"]["model"]
        with vol.batch_upload(force=True) as up:
            # calibration.json + the files it names (classical_tfidf.joblib: our own model);
            # never scores.parquet
            for f in ("calibration.json", c["detectors"]["classical_tfidf"]["joblib_path"]):
                up.put_file(str(Path(cal_dir) / f), f"/assets/calibration/{cal}/{f}")
            for f in Path(model_dir).iterdir():
                if f.suffix in (".json", ".safetensors"):
                    up.put_file(str(f), f"/assets/{rel}/{f.name}")
            tmp = Path("/tmp/aidetect-logits-run.json")
            tmp.write_text(json.dumps({"cal": cal, "out": OUT}))
            up.put_file(str(tmp), "/assets/logits_run.json")
        print(f"[logits] uploaded calibration {cal} and weights to /vol/assets/{rel}; out {OUT}")
    try:
        B._check_max(max_usd)
    except B.BudgetError as e:
        raise SystemExit(f"[logits] refused: {e}") from None
    bl = [b.strip() for b in benches.split(",") if b.strip()]
    t0 = time.time()
    uixs = None
    if scope:   # parquet (bench, text_sha1): only hashes leave the machine, the texts are on the volume
        with vol.batch_upload(force=True) as up:
            up.put_file(scope, "/assets/scope.parquet")
        r = windows_per_text.remote(bl, True)
        wins, uixs = r["n_win"], r["uix"]
    else:
        wins = windows_per_text.remote(bl)
    info_usd = (time.time() - t0) * (2 * B.CPU_PRICE + 8 * B.MEM_PRICE)
    try:
        timing = SLOW_TIMING if not windows_per_s else {**SLOW_TIMING,
                                                        "windows_per_s": windows_per_s}
        plan = B.plan_full(wins, timing, "L4", gpus, max_usd, prep_spent_usd=info_usd,
                           shard_windows=shard_windows)
    except B.BudgetError as e:
        raise SystemExit(f"[logits] refused: {e}") from None
    print(f"[logits] {', '.join(f'{b}: {sum(w)} windows' for b, w in wins.items())}")
    print(f"[logits] {plan.summary()}")
    cls = LogitScorer.with_options(gpu="L4", timeout=plan.shard_timeout_s,
                                   max_containers=plan.gpus, volumes={str(ROOT): vol})
    spend = B.RunningSpend(plan, max_usd, info_usd)
    inputs = [{"bench": s.bench, "index": s.index, "start": s.start, "stop": s.stop}
              | ({"uixs": uixs[s.bench][s.start:s.stop]} if uixs else {})
              for s in plan.shards]
    seen, remaining, total = set(), len(inputs), 0
    for r in cls().score.map(inputs, order_outputs=False, return_exceptions=True):
        remaining -= 1
        if isinstance(r, Exception):
            print(f"[logits] shard failed: {r!r}")
            spend.add(plan.shard_timeout_s)
            continue
        if r["task"] not in seen:
            seen.add(r["task"])
            spend.add(r["load_s"])
        spend.add(r["seconds"])
        total += r["windows"]
        print(f"[logits] {r['bench']}#{r['index']}: {r['windows']} windows in {r['seconds']:.0f}s"
              f"{' (skipped)' if r['skipped'] else ''}; spent ~${spend.spent:.2f}", flush=True)
        if remaining and not spend.may_continue(min(plan.gpus, remaining)):
            print(f"[logits] budget guard: stopping at ~${spend.spent:.2f}; rerun to resume")
            return
    print(f"[logits] done: {total} windows; spent ~${spend.spent:.2f} (check `modal billing`)")


def _fetch(dest: Path | None) -> None:
    if dest is None:
        from .logits import OUT as LOCAL
        dest = LOCAL
    n = 0
    for e in vol.listdir(OUT, recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        rel = Path(e.path.lstrip("/")).relative_to(OUT.lstrip("/"))
        bench, name = rel.parts[0], rel.parts[-1]
        out = dest / bench / "windows" / name
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            vol.read_file_into_fileobj(e.path, f)
        n += 1
    print(f"[logits] fetched {n} files -> {dest}")
