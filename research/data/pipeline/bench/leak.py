"""Overlap between benchmark texts and our own corpus windows (exact and near-duplicate).

    python -m pipeline.bench.leak build [--out PATH]   # local, reads <SSD> windows.parquet

The index holds hashes only, no text: for every window in our windows.parquet (all splits)
    exact  first 8 bytes of sha1(lower-cased normalised window text)
    sig    MinHash signature (NPERM 32-bit values) of its word 5-gram shingles
    split  our split for that window; unseen-domain human windows that calibration 2026.12.2
           used for thresholds (pipeline.train.ood_role) are marked calib_ood; the extra
           DetectRL-X human windows of pipeline.broad_human (if built) are added as calib_x
           (chose 2026.12.3's thresholds) or test_x (held out)
A benchmark text is cut into the same windows as for scoring. A window is an exact match if
its hash is in the index, a near duplicate if an LSH bucket (BANDS x ROWS) gives a candidate
whose signatures agree on >= NEAR_JACCARD of the positions (estimated Jaccard similarity of
the shingle sets). Each text reports the most serious split it matched:
train > calib > calib_ood > calib_x > anything else (in our evaluation only, which is not leakage).
"""
from __future__ import annotations

import argparse
import hashlib
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..textnorm import normalise, windows

NPERM, BANDS, ROWS = 32, 8, 4
SHINGLE = 5
NEAR_JACCARD = 0.7
_P = np.uint64((1 << 61) - 1)
_rng = np.random.default_rng(20261207)
_A = _rng.integers(1, 1 << 32, NPERM, dtype=np.uint64)   # a, x < 2^32: a*x fits in uint64
_B = _rng.integers(0, 1 << 32, NPERM, dtype=np.uint64)
SEVERITY = ["train", "calib", "calib_ood", "calib_x"]  # anything else: our evaluation splits


def exact_hash(window_text: str) -> np.uint64:
    return np.frombuffer(hashlib.sha1(window_text.lower().encode()).digest()[:8], dtype="<u8")[0]


def signature(window_text: str) -> np.ndarray:
    words = window_text.lower().split()
    wh = np.fromiter((zlib.crc32(w.encode()) for w in words), dtype=np.uint64, count=len(words))
    if len(wh) < SHINGLE:
        sh = np.array([int(wh.sum()) if len(wh) else 0], dtype=np.uint64)
    else:
        sh = np.zeros(len(wh) - SHINGLE + 1, dtype=np.uint64)
        for k in range(SHINGLE):   # polynomial combination of 5 consecutive word hashes
            sh = sh * np.uint64(1_000_003) + wh[k:len(wh) - SHINGLE + 1 + k]
    sh = sh & np.uint64(0xFFFFFFFF)
    v = (_A * sh[:, None] % _P + _B) % _P   # universal hash (a*x + b) mod (2^61 - 1)
    return (v.min(axis=0) & np.uint64(0xFFFFFFFF)).astype(np.uint32)


class LeakIndex:
    def __init__(self, exact: np.ndarray, sig: np.ndarray, split: np.ndarray):
        self.split = split
        self.exact: dict[int, int] = {}
        for i, h in enumerate(exact.tolist()):
            if h not in self.exact or self._worse(split[i], split[self.exact[h]]):
                self.exact[h] = i
        self.sig = sig
        self.buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(BANDS)]
        for i, s in enumerate(sig):
            for b in range(BANDS):
                self.buckets[b][s[b * ROWS:(b + 1) * ROWS].tobytes()].append(i)

    @staticmethod
    def _rank(s: str) -> int:
        return SEVERITY.index(s) if s in SEVERITY else len(SEVERITY)

    def _worse(self, a: str, b: str) -> bool:
        return self._rank(a) < self._rank(b)

    @classmethod
    def load(cls, path: Path) -> "LeakIndex":
        z = np.load(path, allow_pickle=False)
        return cls(z["exact"], z["sig"], z["split"].astype(str))

    def check_window(self, w: str) -> tuple[str | None, str | None]:
        """(exact split or None, near split or None) for one window text."""
        ex = self.exact.get(int(exact_hash(w)))
        s = signature(w)
        cand: set[int] = set()
        for b in range(BANDS):
            cand.update(self.buckets[b].get(s[b * ROWS:(b + 1) * ROWS].tobytes(), ()))
        near = None
        for i in cand:
            if (self.sig[i] == s).mean() >= NEAR_JACCARD:
                if near is None or self._worse(self.split[i], near):
                    near = self.split[i]
        return (self.split[ex] if ex is not None else None), near

    def check_texts(self, texts: pd.Series) -> pd.DataFrame:
        """Per text: leak_exact (bool), leak_near (bool, includes exact), leak_split (str, '')."""
        rows = []
        for t in texts.values:
            best, ex_any, near_any = None, False, False
            for w in windows(t):
                ex, near = self.check_window(w.text)
                for s in (ex, near):
                    if s is not None and (best is None or self._worse(s, best)):
                        best = s
                ex_any |= ex is not None
                near_any |= (near is not None) or (ex is not None)
            rows.append((ex_any, near_any, best or ""))
        return pd.DataFrame(rows, columns=["leak_exact", "leak_near", "leak_split"],
                            index=texts.index)


def build(out: Path) -> Path:
    from ..paths import WINDOWS
    from ..train import ood_role

    w = pd.read_parquet(WINDOWS / "windows.parquet",
                        columns=["text", "split", "label", "group_id"])
    split = w.split.astype(str).values.copy()
    ood = (w.split == "unseen_domain") & (w.label == 0)
    split[ood.values] = np.where(w.group_id[ood].map(ood_role) == "calib", "calib_ood",
                                 "unseen_domain")
    # extra human windows (pipeline.broad_human): role calib chose 2026.12.3's thresholds
    from ..broad_human import OUT as XH
    if XH.exists():
        x = pd.read_parquet(XH, columns=["text", "role"])
        w = pd.concat([w[["text"]], x[["text"]]], ignore_index=True)
        split = np.concatenate([split, np.where(x.role == "calib", "calib_x", "test_x")])
    # windows.parquet holds normalised window text already; normalise() is idempotent
    texts = [normalise(t) for t in w.text]
    exact = np.array([exact_hash(t) for t in texts], dtype=np.uint64)
    sig = np.stack([signature(t) for t in texts])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, exact=exact, sig=sig, split=split.astype("U16"))
    print(f"[leak] index of {len(texts)} windows -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB); splits {pd.Series(split).value_counts().to_dict()}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path)
    a = ap.parse_args()
    from ..paths import SSD
    build(a.out or SSD / "bench" / "leak_index.npz")
