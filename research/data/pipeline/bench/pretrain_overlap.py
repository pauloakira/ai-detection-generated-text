"""Do a starting checkpoint's public training sets contain our benchmark or calibration texts?

    cd research/data
    .venv/bin/modal run -m pipeline.bench.pretrain_overlap --max-usd 0.6

Compares the sets behind ShantanuT01/vanguard-ai-text-detector (DACTYL, LLMTrace, MAGA) with the
unattacked benchmark texts already on the aidetect-bench volume and with the human windows of
our calibration table (public corpora only; uploaded as win_id + text and deleted after).
Everything is read and compared inside Modal CPU containers; only a table of ids and numbers
comes back to the Mac.

Method: 6-word shingles of the lower-cased word sequence, one in four kept by hash. For each of
our texts the best single training text is kept: `shared` sampled shingles in common, and
`cov` = shared / shingles of the shorter text. A text counts as contained if cov >= 0.5 and
shared >= 5 (about 20 shingles). A control runs with it: 120-word cuts of RAID texts must be
found in RAID ("control_raid").

Limit: DACTYL 2.0 and the exact subsets used are not published, so absence here does not prove
absence. Every split is checked, so a match may also be a text that was not used for training.
"""
from __future__ import annotations

import re
from pathlib import Path

import modal

from .budget import CPU_PRICE, MEM_PRICE

ROOT = Path("/vol")
TAG = "full-rs100000"
N, KEEP, MAX_POST = 6, 4, 300
MIN_SHARED, MIN_COV = 5, 0.5
CPU, MEM_GIB, TIMEOUT_S = 2, 12, 1500
TMP = "overlap_tmp"
HF = "https://huggingface.co/datasets/{}/resolve/main/{}"
SOURCES = {   # name -> (dataset, file)
    "dactyl_train": ("ShantanuT01/DACTYL", "train.parquet"),
    "dactyl_valid": ("ShantanuT01/DACTYL", "validation.parquet"),
    "dactyl_test": ("ShantanuT01/DACTYL", "test.parquet"),
    "dactyl_pretrain": ("ShantanuT01/DACTYL-Pretraining", "training.parquet"),
    "llmtrace_train": ("iitolstykh/LLMTrace_classification", "train.jsonl"),
    "llmtrace_valid": ("iitolstykh/LLMTrace_classification", "valid.jsonl"),
    "llmtrace_test": ("iitolstykh/LLMTrace_classification", "test.jsonl"),
    "maga_mgb_train": ("anyangsong/MAGA", "train/MGB_train.jsonl"),
    "maga_mgb_val": ("anyangsong/MAGA", "val/MGB_val.jsonl"),
    "maga_train": ("anyangsong/MAGA", "train/MAGA_train.jsonl"),
    "control_raid": ("", ""),
}

app = modal.App("aidetect-pretrain-overlap")
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("pandas>=2.2", "pyarrow>=17", "numpy>=1.26", "requests")
         .add_local_python_source("pipeline"))
vol = modal.Volume.from_name("aidetect-bench")
_WORD = re.compile(r"\w+")
_M = (1 << 64) - 1


def word_hash(words: list[str], cache: dict) -> list[int]:
    import zlib

    out = []
    for w in words:
        h = cache.get(w)
        if h is None:
            b = w.encode("utf-8", "ignore")
            h = cache[w] = (zlib.crc32(b) << 32) | zlib.crc32(b, 0x9E3779B9)
        out.append(h)
    return out


def shingles(texts: list[str], cache: dict):
    """(shingle hash, text index) of the sampled distinct shingles of each text."""
    import numpy as np

    flat, owner = [], []
    for i, t in enumerate(texts):
        hs = word_hash(_WORD.findall((t or "").lower()), cache)
        flat.extend(hs)
        owner.extend([i] * len(hs))
    a, o = np.array(flat, np.uint64), np.array(owner, np.int64)
    if len(a) < N:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64)
    h = np.zeros(len(a) - N + 1, np.uint64)
    for k in range(N):
        h = h * np.uint64(0x9E3779B97F4A7C15) + a[k:len(a) - N + 1 + k]
    h ^= h >> np.uint64(31)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(29)
    ok = (o[:len(h)] == o[N - 1:]) & (h % np.uint64(KEEP) == 0)
    d = np.unique(np.rec.fromarrays([h[ok], o[:len(h)][ok]], names="h,o"))
    return d.h.copy(), d.o.copy()


class Index:
    def __init__(self, texts: list[str]):
        import numpy as np

        self.n = len(texts)
        hs, os_, cache = [], [], {}
        for i in range(0, len(texts), 20000):
            h, o = shingles(texts[i:i + 20000], cache)
            hs.append(h)
            os_.append(o + i)
        h, o = np.concatenate(hs), np.concatenate(os_)
        self.size = np.bincount(o, minlength=self.n)
        s = np.argsort(h, kind="stable")
        self.own = o[s]
        self.key, self.start, self.cnt = np.unique(h[s], return_index=True, return_counts=True)

    def best(self, texts: list[str], cache: dict):
        """(our text, train text, shared, cov) for the best pairs of this batch."""
        import numpy as np

        h, o = shingles(texts, cache)
        tsize = np.bincount(o, minlength=len(texts))
        p = np.minimum(np.searchsorted(self.key, h), len(self.key) - 1)
        ok = (self.key[p] == h) & (self.cnt[p] <= MAX_POST)
        p, o = p[ok], o[ok]
        c = self.cnt[p]
        if not len(p):
            return [np.zeros(0)] * 4
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        ours = self.own[np.repeat(self.start[p], c) + off]
        pair, shared = np.unique(ours * len(texts) + np.repeat(o, c), return_counts=True)
        ours, tr = pair // len(texts), pair % len(texts)
        cov = shared / np.maximum(1, np.minimum(self.size[ours], tsize[tr]))
        k = shared >= MIN_SHARED
        return ours[k], tr[k], shared[k], cov[k]


def _rows(source: str):
    """Batches of (text, label) with label human/ai, English only."""
    import json

    import pandas as pd
    import pyarrow.parquet as pq
    import requests

    repo, f = SOURCES[source]
    if source == "control_raid":
        d = pd.read_parquet(ROOT / "data" / TAG / "raid_slice.parquet", columns=["text", "attack"])
        d = d[d.attack == "none"].text.drop_duplicates()
        yield [(" ".join(t.split()[:120]), "control") for t in d]
        return
    path = Path("/tmp") / Path(f).name
    with requests.get(HF.format(repo, f), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path, "wb") as fh:
            for c in r.iter_content(1 << 22):
                fh.write(c)
    if path.suffix == ".parquet":
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        cols = [c for c in ("text", "model") if c in names]
        for b in pf.iter_batches(batch_size=5000, columns=cols):
            d = b.to_pydict()
            m = d.get("model") or ["human"] * len(d["text"])
            yield [(t, "human" if x == "human" else "ai") for t, x in zip(d["text"], m)]
        return
    buf = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            j = json.loads(line)
            if j.get("lang", "eng") != "eng":
                continue
            buf.append((j["text"], "human" if (j.get("label") or j.get("model")) == "human"
                        or j.get("model") == "human" else "ai"))
            if len(buf) == 5000:
                yield buf
                buf = []
    if buf:
        yield buf


@app.function(image=image, cpu=CPU, memory=MEM_GIB * 1024, timeout=TIMEOUT_S, retries=0,
              volumes={str(ROOT): vol}, scaledown_window=2, max_containers=len(SOURCES))
def compare(source: str) -> dict:
    import io
    import time

    import numpy as np
    import pandas as pd

    t0 = time.time()
    vol.reload()
    parts = []
    for b in ("raid_slice", "detectrl", "mage"):
        d = pd.read_parquet(ROOT / "data" / TAG / f"{b}.parquet",
                            columns=["text_sha1", "text", "attack", "label", "domain"])
        d = d[d.attack == "none"].drop_duplicates("text_sha1")
        parts.append(d.rename(columns={"text_sha1": "id"}).assign(set=b))
    own = pd.read_parquet(ROOT / TMP / "own.parquet").rename(columns={"win_id": "id"})
    ours = pd.concat(parts + [own.assign(set="own_human", label=0)], ignore_index=True)
    ix = Index(ours.text.tolist())
    best = {}
    n = {"human": 0, "ai": 0, "control": 0}
    cache: dict = {}
    for rows in _rows(source):
        for _, l in rows:
            n[l] += 1
        a, tr, sh, cov = ix.best([t for t, _ in rows], cache)
        for i in np.lexsort((sh, cov)) if len(a) else []:   # later = better
            k = int(a[i])
            if k not in best or (cov[i], sh[i]) > best[k][:2]:
                best[k] = (float(cov[i]), int(sh[i]), rows[int(tr[i])][1])
        if len(cache) > 3_000_000:
            cache.clear()
    r = ours.iloc[list(best)][["set", "id", "label", "domain"]].copy()
    r[["cov", "shared", "train_label"]] = list(best.values()) if best else np.zeros((0, 3))
    buf = io.BytesIO()
    r.assign(source=source).to_parquet(buf, index=False)
    return {"source": source, "n_train": n, "seconds": time.time() - t0,
            "n_ours": ours.groupby("set").size().to_dict(), "parquet": buf.getvalue()}


@app.local_entrypoint()
def main(max_usd: float, only: str = ""):
    import io
    import json

    import pandas as pd

    from ..paths import SSD, WINDOWS

    names = [s for s in (only.split(",") if only else SOURCES)]
    rate = CPU * CPU_PRICE + MEM_GIB * MEM_PRICE
    ceiling = len(names) * TIMEOUT_S * rate
    print(f"[overlap] {len(names)} containers, hard ceiling ${ceiling:.2f} (max ${max_usd:.2f})")
    if ceiling > max_usd:
        raise SystemExit("ceiling above --max-usd: nothing started")
    w = pd.read_parquet(WINDOWS / "windows_2026.12.4.parquet",
                        columns=["win_id", "text", "label", "source", "attack", "academic"])
    w = w[(w.label == 0) & (w.attack == "none")]
    w["domain"] = w.source + ":" + w.academic.map({True: "academic", False: "other"})
    buf = io.BytesIO()
    w[["win_id", "text", "domain"]].to_parquet(buf, index=False)
    buf.seek(0)
    with vol.batch_upload(force=True) as up:
        up.put_file(buf, f"/{TMP}/own.parquet")
    out = SSD / "bench" / "pretrain_overlap"
    out.mkdir(parents=True, exist_ok=True)
    meta, sec = {}, 0.0
    for r in compare.map(names, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"[overlap] FAILED {r!r}")
            continue
        (out / f"{r['source']}.parquet").write_bytes(r.pop("parquet"))
        sec += r["seconds"]
        meta[r["source"]] = r
        print(f"[overlap] {r['source']}: {r['n_train']} in {r['seconds']:.0f}s", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    vol.remove_file(f"/{TMP}", recursive=True)
    print(f"[overlap] done, ~${sec * rate:.2f}")


def report(out: Path | None = None):
    """Share of our texts contained in the training sets, by set, label and domain."""
    import pandas as pd

    from ..paths import SSD

    out = out or SSD / "bench" / "pretrain_overlap"
    d = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("*.parquet"))])
    return d[(d["cov"] >= MIN_COV) & (d.shared >= MIN_SHARED)]
