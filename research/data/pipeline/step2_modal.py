"""Step 2's jobs on Modal: overlap check (CPU), back-translation (L4), small edits (docs 14.9).

    .venv/bin/modal run -m pipeline.step2_modal --mode check --max-usd 0.15
    .venv/bin/modal run -m pipeline.step2_modal --mode translate --limit 10 --max-usd 0.80
    .venv/bin/modal run -m pipeline.step2_modal --mode translate --max-usd 0.80

Uploads public peS2o abstracts and our own generations only. One container, hard timeout, no
retries; nothing starts if the timeout's cost is above --max-usd.
"""
from __future__ import annotations

import os

import modal

from .bench.budget import CPU_PRICE, MEM_PRICE, gpu_rate

CHECK_S, TRANSLATE_S, STARTUP_S = int(os.environ.get("S2_CHECK_MIN", 25)) * 60, 40 * 60, 300
TAG = "full-rs100000"
MADLAD, OPUS = "google/madlad400-3b-mt", ("Helsinki-NLP/opus-mt-en-zh", "Helsinki-NLP/opus-mt-zh-en")

app = modal.App("aidetect-step2")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.15.0", "transformers==5.25.0", "pandas>=2.2", "pyarrow>=17",
                         "numpy>=1.26", "sentencepiece", "sacremoses", "protobuf", "nltk",
                         "safetensors", "accelerate")
         .env({"HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "true",
               "S2_CHECK_MIN": str(CHECK_S // 60)})
         .add_local_python_source("pipeline"))
bench = modal.Volume.from_name("aidetect-bench")


@app.function(image=image, cpu=4, memory=16384, timeout=CHECK_S, retries=0,
              volumes={"/bench": bench})
def check(cand: list[dict], own_index: bytes) -> dict:
    """Ids whose abstract nearly copies a benchmark text (RAID, DetectRL with all 2,800 arXiv
    sources, MAGE) or a window of ours outside the train split; or whose title is a DetectRL one."""
    import io
    import re

    import numpy as np
    import pandas as pd

    from pipeline.bench.leak import LeakIndex, exact_hash, signature
    from pipeline.stage1 import fetch_master
    from pipeline.textnorm import normalise, windows

    key = lambda t: re.sub(r"\W+", "", str(t).lower())  # noqa: E731
    master = fetch_master()
    texts = {r["abstract"] for r in master}
    titles = {key(r.get("title", "")) for r in master} - {""}
    for b in ("raid_slice", "detectrl", "mage"):
        d = pd.read_parquet(f"/bench/data/{TAG}/{b}.parquet")
        if b == "raid_slice":
            d = d[d.domain == "abstracts"]
        if "attack" in d:
            d = d[d.attack.fillna("none").isin(["none", ""])]     # edited copies add nothing
        texts |= set(d.text)
    ws = [w.text for t in texts for w in windows(normalise(t), already_normalised=True)]
    ix = LeakIndex(np.array([exact_hash(w) for w in ws], dtype=np.uint64),
                   np.stack([signature(w) for w in ws]), np.array(["bench"] * len(ws)))
    c = pd.DataFrame(cand)
    out = {i: "benchmark" for i in c.id[ix.check_texts(c.abstract).leak_near]}
    out |= {i: "title" for i, t in zip(c.id, c.title) if key(t) in titles}
    own = LeakIndex.load(io.BytesIO(own_index)).check_texts(c.abstract)
    out |= {i: "ours:" + s for i, s in zip(c.id[own.leak_near], own.leak_split[own.leak_near])}
    return {"bench_texts": len(texts), "windows": len(ws), "titles": len(titles), "hits": out}


def edit_char(text: str, rng) -> str:
    """Typos and look-alike tricks in 5-20 % of the words (the kinds DeepWordBug, TextBugger and
    RAID's misspelling use)."""
    import numpy as np

    w = text.split()
    for i in np.flatnonzero(rng.random(len(w)) < rng.uniform(0.05, 0.20)):
        t = w[i]
        if len(t) < 4 or not t[1:-1].isalpha():
            continue
        j, op = int(rng.integers(1, len(t) - 2)), int(rng.integers(6))
        ch = chr(int(rng.integers(97, 123)))
        sub = {"o": "0", "l": "1", "i": "1", "a": "@", "e": "3", "s": "5"}.get(t[j], ch)
        w[i] = [t[:j] + t[j + 1] + t[j] + t[j + 2:], t[:j] + t[j + 1:], t[:j] + ch + t[j:],
                t[:j] + ch + t[j + 1:], t[:j] + " " + t[j:], t[:j] + sub + t[j + 1:]][op]
    return " ".join(w)


def edit_word(text: str, rng, synonyms) -> str:
    """WordNet synonyms for 10-50 % of the content words (RAID's synonym edit, TextFooler's kind)."""
    import re

    share = rng.uniform(0.10, 0.50)

    def one(m):
        t = m.group(0)
        if len(t) < 4 or rng.random() >= share:
            return t
        s = synonyms(t.lower())
        if not s:
            return t
        n = s[int(rng.integers(len(s)))]
        return n.capitalize() if t[0].isupper() else n

    return re.sub(r"[A-Za-z]+", one, text)


@app.function(image=image, gpu="L4", cpu=4, memory=16384, timeout=TRANSLATE_S, retries=0,
              startup_timeout=STARTUP_S, scaledown_window=2, max_containers=1)
def translate(rows: list[dict]) -> dict:
    import functools
    import time

    import nltk
    import numpy as np
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from pipeline.step2 import _h, sentences

    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn

    @functools.lru_cache(None)
    def synonyms(t: str) -> list[str]:
        ss = wn.synsets(t)[:3]
        return sorted({x.name() for s in ss for x in s.lemmas()
                       if x.name().isalpha() and x.name().islower() and x.name() != t})

    out, info = [], {}
    for r in rows:
        if r["job"] in ("char", "word", "both"):
            rng = np.random.default_rng(_h("edit", r["id"]))    # same strength for both labels
            t = r["text"]
            if r["job"] != "char":
                t = edit_word(t, rng, synonyms)
            if r["job"] != "word":
                t = edit_char(t, rng)
            out.append(r | {"text": t})

    def mt(repo: str, sents: list[str], prefix: str = "") -> list[str]:
        sha = model_info(repo).sha
        info[repo] = sha
        tok = AutoTokenizer.from_pretrained(repo, revision=sha)
        # MADLAD overflows in fp16 (T5 family), so bf16; OPUS is small enough for fp32
        m = AutoModelForSeq2SeqLM.from_pretrained(
            repo, revision=sha, dtype=torch.bfloat16 if prefix else torch.float32).cuda().eval()
        order = np.argsort([len(s) for s in sents])[::-1]
        res, i = [""] * len(sents), 0
        while i < len(order):           # longest first, so a batch too big fails at once
            n = max(1, min(64, 9000 // max(len(sents[order[i]]), 1)))
            ix = order[i:i + n]
            i += n
            b = tok([prefix + sents[j] for j in ix], return_tensors="pt", padding=True,
                    truncation=True, max_length=400).to("cuda")
            with torch.no_grad():
                g = m.generate(**b, max_new_tokens=min(400, 2 * b.input_ids.shape[1] + 20),
                               num_beams=2, no_repeat_ngram_size=0)
            for j, s in zip(ix, tok.batch_decode(g, skip_special_tokens=True)):
                res[j] = s.strip()
        del m
        torch.cuda.empty_cache()
        return res

    sample = []
    for job in ("opus", "madlad"):
        rs = [r for r in rows if r["job"] == job]
        if not rs:
            continue
        t0 = time.time()
        ss = [sentences(r["text"]) for r in rs]
        flat = [s for x in ss for s in x]
        if job == "madlad":
            zh = mt(MADLAD, flat, "<2zh> ")
            en = mt(MADLAD, zh, "<2en> ")
        else:
            zh = mt(OPUS[0], flat)
            en = mt(OPUS[1], zh)
        sample.append((flat[0], zh[0], en[0]))
        k = 0
        for r, x in zip(rs, ss):
            out.append(r | {"text": " ".join(en[k:k + len(x)])})
            k += len(x)
        info[job] = {"texts": len(rs), "sentences": len(flat), "seconds": round(time.time() - t0)}
        print(job, info[job], flush=True)
    return {"rows": out, "info": info, "sample": sample}


@app.local_entrypoint()
def main(mode: str, max_usd: float, limit: int = 0, out: str = ""):
    import json

    import pandas as pd

    from .paths import DATASETS, SSD
    from .step2 import OUT

    OUT = DATASETS / out if out else OUT  # noqa: N806 - e.g. --out fourclass
    cpu = 4 * CPU_PRICE + 16 * MEM_PRICE
    ceiling = CHECK_S * cpu if mode == "check" else (TRANSLATE_S + STARTUP_S) * gpu_rate("L4")
    print(f"[step2] {mode}: hard ceiling ${ceiling:.2f} (max ${max_usd:.2f})")
    if ceiling > max_usd:
        raise SystemExit("ceiling above --max-usd: nothing started")
    if mode == "check":
        c = pd.read_parquet(OUT / "candidates.parquet")
        r = check.remote(c[["id", "title", "abstract"]].to_dict("records"),
                         (SSD / "bench" / "leak_index_2026.12.5.npz").read_bytes())
        hits = r.pop("hits")
        print(f"[step2] {r}; hits {pd.Series(hits, dtype=object).value_counts().to_dict()}")
        pd.DataFrame({"id": list(hits), "why": list(hits.values())}).astype(str).to_parquet(
            OUT / "overlap.parquet", index=False)
    elif mode == "translate":
        t = pd.read_parquet(OUT / "to_modal.parquet")
        if limit:
            t = t.groupby(["job", "label"]).head(limit)
        r = translate.remote(t.to_dict("records"))
        print(json.dumps(r["info"], indent=1), *r["sample"], sep="\n")
        pd.DataFrame(r["rows"]).to_parquet(
            OUT / ("from_modal_pilot.parquet" if limit else "from_modal.parquet"), index=False)
    else:
        raise SystemExit(f"unknown mode {mode}")
