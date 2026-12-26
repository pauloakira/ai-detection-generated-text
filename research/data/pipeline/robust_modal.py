"""Score weight mixes of base-size ModernBERT detectors on Modal (docs section 13).

    cd research/data
    .venv/bin/modal run -m pipeline.robust_modal --mode prepare --max-usd 0.15
    RB_TIMEOUT_MIN=20 .venv/bin/modal run -m pipeline.robust_modal --mode score \
        --part choose --specs "A=1.0*A;SA50=0.5*S+0.5*A" --max-usd 0.45
    .venv/bin/modal run -m pipeline.robust_modal --mode fetch-weights --specs "..." --dest <dir>

    RB_TIMEOUT_MIN=28 .venv/bin/modal run -m pipeline.robust_modal --mode train \
        --runs '{"anchor100": {"anchor": 100, "avg_from": 0.5}}' --max-usd 0.60

A spec is name=w*CKPT+w*CKPT...; the weights must sum to 1. Checkpoints: S (the public starting
detector), A (2026.12.4's fine-tune), B (2026.12.5's), or a run of --mode
train, as <run> (last weights) or <run>/avg (mean along the run). Mixing is done on fp32 weights, scoring in fp16 as
in pipeline.features.

prepare uploads windows_reduced.parquet (public corpora and our own generations) without the
fine-tuning rows; the benchmark texts are already on the aidetect-bench volume. Parts:
    cal     windows that fit the score map and the thresholds (always needed)
    choose  benchmark half for choosing
    final   benchmark half for the verdict, MAGE, and our own held-out windows
Only scores come back, to <SSD>/bench/robust/<name>/<part>.parquet (key, logit).

train runs pipeline.finetune.train once per entry of --runs (keyword arguments of that function;
"data" picks finetune_reduced, the default, finetune2, or
finetune2_norewrite from pipeline.stage1, or step2_p / step2_q from pipeline.step2), one GPU container each, in parallel.
Weights stay on the volume until --mode fetch-weights.

Billing: one GPU container per run, a hard timeout, no retries; nothing starts if the timeout plus
start-up, times the number of containers, costs more than --max-usd. Each mix is saved as soon as it is scored.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import modal

from .bench.budget import CPU_PRICE, MEM_PRICE, gpu_rate

TIMEOUT_MIN = int(os.environ.get("RB_TIMEOUT_MIN", 20))
STARTUP_TIMEOUT_S = int(os.environ.get("RB_STARTUP_S", 300))
PREP_TIMEOUT_S = int(os.environ.get("RB_PREP_TIMEOUT_MIN", 20)) * 60
VOLUME = "aidetect-robust"
TAG = "full-rs100000"
S_REPO, S_REV = "GeorgeDrayson/modernbert-ai-detection", "08f218f1d05791ad99c26ede421f69c781a50360"
KNOWN = {"A": "/bench/assets/models/modernbert-ft-20261205",
         "B": "/bench/assets/datasets/staging_models/modernbert-ft-20261210"}

app = modal.App("aidetect-robust")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "pandas>=2.2", "pyarrow>=17",
                         "numpy>=1.26", "scikit-learn==1.9.1", "safetensors", "joblib>=1.4",
                         "scipy>=1.13")
         .env({"HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "true",
               "RB_TIMEOUT_MIN": str(TIMEOUT_MIN), "RB_PREP_TIMEOUT_MIN": str(PREP_TIMEOUT_S // 60),
               "RB_STARTUP_S": str(STARTUP_TIMEOUT_S)})
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
bench = modal.Volume.from_name("aidetect-bench")


def parse_specs(text: str) -> dict[str, dict[str, float]]:
    out = {}
    for item in filter(None, (s.strip() for s in text.split(";"))):
        name, expr = item.split("=")
        terms: dict[str, float] = {}
        for t in expr.split("+"):
            w, ck = t.split("*")
            terms[ck.strip()] = terms.get(ck.strip(), 0.0) + float(w)
        if abs(sum(terms.values()) - 1) > 1e-6:
            raise ValueError(f"{name}: weights sum to {sum(terms.values())}")
        out[name.strip()] = terms
    return out


def mix(states: list[dict], weights: list[float]) -> dict:
    """Weighted average of state dicts with the same keys and shapes."""
    if any(s.keys() != states[0].keys() for s in states):
        raise ValueError("checkpoints have different parameters")
    return {k: sum(w * s[k].float() for w, s in zip(weights, states)) for k in states[0]}


@app.function(image=image, cpu=4, memory=16384, timeout=PREP_TIMEOUT_S, retries=0,
              volumes={"/rob": vol, "/bench": bench})
def prepare() -> dict:
    """Windows of every part, tokenised once."""
    import pandas as pd
    from transformers import AutoTokenizer

    from pipeline.bench.score import split_windows
    from pipeline.textnorm import MAX_TOKENS

    vol.reload()
    own = pd.read_parquet("/rob/in/windows.parquet")
    scope = pd.read_parquet("/rob/in/split.parquet")
    rows = [own.rename(columns={"win_id": "key"})[["key", "part", "text"]]]
    for b, sc in scope.groupby("bench"):
        d = pd.read_parquet(f"/bench/data/{TAG}/{b}.parquet", columns=["text_sha1", "text"])
        d = d[d.text_sha1.isin(sc.text_sha1)].drop_duplicates("text_sha1").reset_index(drop=True)
        missing = set(sc.text_sha1) - set(d.text_sha1)
        assert not missing, f"{b}: {len(missing)} texts not on the volume"
        w = split_windows(d.text)
        sha = d.text_sha1.values[w.tix.values]
        ix = w.groupby("tix").cumcount()
        rows.append(pd.DataFrame({"key": [f"{b}|{s}|{i}" for s, i in zip(sha, ix)],
                                  "part": pd.Series(sha).map(
                                      sc.set_index("text_sha1").part).values,
                                  "text": w.text.values}))
    t = pd.concat(rows, ignore_index=True)
    tok = AutoTokenizer.from_pretrained(S_REPO, revision=S_REV)
    t["ids"] = tok(t.text.tolist(), truncation=True, max_length=MAX_TOKENS).input_ids
    t.drop(columns="text").to_parquet("/rob/tokens.parquet", index=False)
    vol.commit()
    return t.part.value_counts().to_dict()


@app.function(image=image, cpu=4, memory=16384, timeout=PREP_TIMEOUT_S, retries=0,
              volumes={"/rob": vol, "/bench": bench})
def prepare_dev(extra: bool = False, glue: bool = False) -> dict:
    """Stage 1 (docs section 14.7): our calibration windows plus the choosing part of DetectRL's
    never-scored arXiv texts. The rest of those sources is counted, not tokenised or scored.
    extra (section 14.9): also step 2's polished calibration texts and the benchmarks' choose half.
    glue (section 16.9): normaliser version 2, the glued-sentence repair on every window."""
    import pandas as pd
    from transformers import AutoTokenizer

    from pipeline.bench.leak import LeakIndex
    from pipeline.bench.score import split_windows
    from pipeline.stage1 import fetch_master, part_of, texts_of
    from pipeline.textnorm import MAX_TOKENS

    vol.reload()
    own = pd.read_parquet("/rob/in/windows.parquet")
    rows = [own[own.part == "cal"].rename(columns={"win_id": "key"})[["key", "part", "text"]]]
    if extra:
        rows.append(pd.read_parquet("/rob/in/extra.parquet").rename(columns={"win_id": "key"}))
        sp = pd.read_parquet("/rob/in/split.parquet")
        for b, sc in sp[(sp.part == "choose") & sp.bench.isin(["raid_slice", "detectrl"])
                        ].groupby("bench"):
            d = pd.read_parquet(f"/bench/data/{TAG}/{b}.parquet", columns=["text_sha1", "text"])
            d = d[d.text_sha1.isin(sc.text_sha1)].drop_duplicates("text_sha1")
            assert len(d) == sc.text_sha1.nunique(), f"{b}: texts missing on the volume"
            d = d.reset_index(drop=True)
            w = split_windows(d.text)
            rows.append(pd.DataFrame({
                "key": [f"{b}|{s}|{i}" for s, i in zip(d.text_sha1.values[w.tix.values],
                                                       w.groupby("tix").cumcount())],
                "part": "choose", "text": w.text.values}))
    seen = set(pd.read_parquet(f"/bench/data/{TAG}/detectrl.parquet",
                               columns=["text_sha1"]).text_sha1)
    d = texts_of(fetch_master(), seen)
    d["part"] = d.id.map(part_of)
    info = {"unseen": d.groupby(["part", "kind"]).size().unstack(0).to_dict()}
    d = d[d.part == "dev"].reset_index(drop=True)
    # all human originals and AI texts of the part against every window we trained or calibrated on
    ix = LeakIndex.load("/rob/in/leak_index.npz")
    lk = ix.check_texts(d.text)
    hit = lk.leak_near & lk.leak_split.isin(["train", "calib", "calib_ood", "calib_x"])
    info["leaked"] = d[hit].groupby("kind").size().to_dict()
    d = d[~d.id.isin(set(d.id[hit]))].reset_index(drop=True)
    w = split_windows(d.text)
    n = w.groupby("tix").cumcount()
    t = d.loc[w.tix.values]
    rows.append(pd.DataFrame({"key": [f"{k}|{i}|{g}|{j}" for k, i, g, j in
                                      zip(t.kind, t.id, t.llm, n)],
                              "part": "dev", "text": w.text.values}))
    t = pd.concat(rows, ignore_index=True)
    if glue:
        from pipeline.textnorm import repair_glue

        info["repaired"] = int((t.text != t.text.map(repair_glue)).sum())
        t["text"] = t.text.map(repair_glue)
    tok = AutoTokenizer.from_pretrained(S_REPO, revision=S_REV)
    t["ids"] = tok(t.text.tolist(), truncation=True, max_length=MAX_TOKENS).input_ids
    t.drop(columns="text").to_parquet("/rob/tokens.parquet", index=False)
    vol.commit()
    return info | {"windows": t.part.value_counts().to_dict()}


@app.function(image=image, cpu=4, memory=16384, timeout=PREP_TIMEOUT_S, retries=0,
              volumes={"/rob": vol})
def prepare_fix() -> dict:
    """Windows made locally (key, part, text), e.g. pipeline.glue_check or pipeline.fourclass."""
    import pandas as pd
    from transformers import AutoTokenizer

    from pipeline.textnorm import MAX_TOKENS

    vol.reload()
    t = pd.read_parquet("/rob/in/fix.parquet")
    tok = AutoTokenizer.from_pretrained(S_REPO, revision=S_REV)
    t["ids"] = tok(t.text.tolist(), truncation=True, max_length=MAX_TOKENS).input_ids
    t.drop(columns="text").to_parquet("/rob/tokens.parquet", index=False)
    vol.commit()
    return t.part.value_counts().to_dict()


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=TIMEOUT_MIN * 60, retries=0,
              startup_timeout=STARTUP_TIMEOUT_S, volumes={"/rob": vol, "/bench": bench},
              scaledown_window=2, max_containers=1)
def score(specs: dict, parts: list[str], save_weights: bool = False) -> list[dict]:
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForSequenceClassification

    vol.reload()
    s_dir = snapshot_download(S_REPO, revision=S_REV)
    where = lambda c: (s_dir if c == "S" else KNOWN.get(c) or f"/rob/models/{c}")  # noqa: E731
    cache: dict[str, dict] = {}

    def state(c: str) -> dict:
        if c not in cache:
            cache[c] = load_file(f"{where(c)}/model.safetensors")
        return cache[c]

    t = pd.read_parquet("/rob/tokens.parquet")
    t = t[t.part.isin(parts)].reset_index(drop=True)
    lens = t.ids.map(len).values
    order = np.argsort(lens, kind="stable")
    batches, i = [], 0
    while i < len(order):
        n = max(1, 32768 // max(int(lens[order[min(i + 255, len(order) - 1)]]), 1))
        batches.append(order[i:i + n])
        i += n
    from pipeline.finetune import ai_logit

    models: dict[int, object] = {}

    def model_for(k: int):
        """S's encoder with a k-class head (the head's weights are replaced by the mix)."""
        if k not in models:
            models[k] = AutoModelForSequenceClassification.from_pretrained(
                s_dir, dtype=torch.float16, num_labels=k,
                ignore_mismatched_sizes=True).to("cuda").eval()
        return models[k]

    pad = model_for(2).config.pad_token_id
    res = []
    for name, terms in specs.items():
        t0 = time.time()
        w = mix([state(c) for c in terms], list(terms.values()))
        model = model_for(int(w["classifier.weight"].shape[0]))
        miss = model.load_state_dict({k: v.half() for k, v in w.items()}, strict=True)
        assert not miss.missing_keys and not miss.unexpected_keys
        out = np.empty(len(t))
        for b in batches:
            L = int(lens[b].max())
            ids = np.full((len(b), L), pad, dtype=np.int64)
            mask = np.zeros((len(b), L), dtype=np.int64)
            for j, k in enumerate(b):
                ids[j, :lens[k]] = t.ids.values[k]
                mask[j, :lens[k]] = 1
            with torch.no_grad():
                lg = model(input_ids=torch.from_numpy(ids).cuda(),
                           attention_mask=torch.from_numpy(mask).cuda()).logits.float()
            out[b] = ai_logit(lg).cpu().double().numpy()
        for p in parts:
            d = Path(f"/rob/scores/{name}")
            d.mkdir(parents=True, exist_ok=True)
            m = (t.part == p).values
            pd.DataFrame({"key": t.key.values[m], "logit": out[m]}).to_parquet(
                d / f"{p}.parquet", index=False)
        if save_weights:
            d = Path(f"/rob/weights/{name}")
            d.mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in w.items()}, d / "model.safetensors",
                      metadata={"format": "pt"})
        vol.commit()
        res.append({"name": name, "windows": len(t), "seconds": round(time.time() - t0, 1)})
        print(res[-1], flush=True)
    return res


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=TIMEOUT_MIN * 60, retries=0,
              startup_timeout=STARTUP_TIMEOUT_S, volumes={"/rob": vol}, scaledown_window=2,
              max_containers=4)
def train_run(name: str, recipe: dict) -> dict:
    from pipeline.finetune import train

    vol.reload()
    recipe = dict(recipe)
    data = recipe.pop("data", "finetune_reduced")
    base = {"base_revision": S_REV} if "base" not in recipe else {}
    log = train(Path(f"/rob/in/{data}.parquet"), Path(f"/rob/models/{name}"), **base, **recipe)
    vol.commit()
    return {"name": name, **{k: v for k, v in log.items() if k != "history"}}


def _fetch(prefix: str, dest: Path) -> int:
    n = 0
    for e in vol.listdir(prefix, recursive=True):
        if e.type != modal.volume.FileEntryType.FILE:
            continue
        out = dest / Path(e.path.lstrip("/")).relative_to(prefix.lstrip("/"))
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            vol.read_file_into_fileobj(e.path, f)
        n += 1
    return n


@app.local_entrypoint()
def main(mode: str, max_usd: float = 0.0, specs: str = "", part: str = "choose",
         with_cal: bool = True, runs: str = "", save_weights: bool = False, dest: str = "",
         src: str = "glue/fix.parquet"):
    from .paths import DATASETS, SSD, WINDOWS

    if mode in ("prepare", "prepare-dev", "prepare-step2", "prepare-fourclass"):
        ceiling = PREP_TIMEOUT_S * (4 * CPU_PRICE + 16 * MEM_PRICE)
        if ceiling > max_usd:
            raise SystemExit(f"ceiling ${ceiling:.2f} above --max-usd: nothing started")
        from .robust import own_windows
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            own_windows(WINDOWS, DATASETS).to_parquet(f"{tmp}/w.parquet", index=False)
            with vol.batch_upload(force=True) as up:
                up.put_file(f"{tmp}/w.parquet", "/in/windows.parquet")
                up.put_file(str(SSD / "bench" / "robust_split.parquet"), "/in/split.parquet")
                if mode in ("prepare-step2", "prepare-fourclass"):
                    d = "fourclass" if mode == "prepare-fourclass" else "step2"
                    up.put_file(str(DATASETS / d / "extra_windows.parquet"), "/in/extra.parquet")
                if mode != "prepare":
                    up.put_file(str(SSD / "bench" / "leak_index_2026.12.5.npz"),
                                "/in/leak_index.npz")
        r = prepare.remote() if mode == "prepare" else prepare_dev.remote(
            mode in ("prepare-step2", "prepare-fourclass"), mode == "prepare-fourclass")
        print(f"[robust] windows per part: {r}")
        return
    if mode == "prepare-fix":
        ceiling = PREP_TIMEOUT_S * (4 * CPU_PRICE + 16 * MEM_PRICE)
        if ceiling > max_usd:
            raise SystemExit(f"ceiling ${ceiling:.2f} above --max-usd: nothing started")
        with vol.batch_upload(force=True) as up:
            up.put_file(str(DATASETS / src), "/in/fix.parquet")
        print(f"[robust] windows per part: {prepare_fix.remote()}")
        return
    if mode == "upload-weights":     # e.g. --specs V2 --src <staging>/models/V2 (no compute)
        with vol.batch_upload(force=True) as up:
            for name in specs.split(","):
                up.put_file(str(Path(src) / "model.safetensors"), f"/models/{name}/model.safetensors")
        print(f"[robust] uploaded {specs}")
        return
    if mode == "fetch-weights":
        for name in parse_specs(specs):
            print(f"[robust] {_fetch(f'/weights/{name}', Path(dest) / name)} files -> {dest}/{name}")
        return
    if mode == "train":
        import json

        todo = json.loads(runs)
        ceiling = len(todo) * (TIMEOUT_MIN * 60 + STARTUP_TIMEOUT_S) * gpu_rate("L4")
        print(f"[robust] {len(todo)} runs: hard ceiling ${ceiling:.2f} (max ${max_usd:.2f})")
        if ceiling > max_usd:
            raise SystemExit("ceiling above --max-usd: nothing started (lower RB_TIMEOUT_MIN)")
        with vol.batch_upload(force=True) as up:
            for d in {r.get("data", "finetune_reduced") for r in todo.values()}:
                up.put_file(str(DATASETS / d / "ft_data.parquet"), f"/in/{d}.parquet")
        logs = SSD / "bench" / "robust" / "train_logs"
        logs.mkdir(parents=True, exist_ok=True)
        for r in train_run.starmap(todo.items(), return_exceptions=True):
            print(f"[robust] {r}")
            if isinstance(r, dict):
                (logs / f"{r['name']}.json").write_text(json.dumps(r, indent=1))
        return
    if mode != "score":
        raise SystemExit(f"unknown mode {mode}")
    sp = parse_specs(specs)
    ceiling = (TIMEOUT_MIN * 60 + STARTUP_TIMEOUT_S) * gpu_rate("L4")
    print(f"[robust] {len(sp)} mixes, part {part}: hard ceiling ${ceiling:.2f} (max ${max_usd:.2f})")
    if ceiling > max_usd:
        raise SystemExit("ceiling above --max-usd: nothing started (lower RB_TIMEOUT_MIN)")
    parts = (["cal"] if with_cal else []) + part.split(",")
    t0 = time.time()
    for r in score.remote(sp, parts, save_weights):
        print(f"[robust] {r}")
    print(f"[robust] wall {time.time() - t0:.0f}s")
    for name in sp:
        _fetch(f"/scores/{name}", SSD / "bench" / "robust" / name)
