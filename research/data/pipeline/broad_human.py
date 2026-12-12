"""Extra human windows for threshold choice and its held-out check (calibration 2026.12.3).

    python -m pipeline.broad_human

Source: DetectRL-X human documents already on the SSD (datasets/docs/detectrl_x.parquet) that
never became windows (pipeline.build caps unseen-domain DetectRL-X at 300 docs per genre) and
whose group shares no window with the main table. Genres: news, novel, SEO, webtext, wiki;
none of them is a genre of the public benchmarks (RAID, MAGE, DetectRL). Each document gets
the same role as calib_ood uses (pipeline.train.ood_role on group_id): role "calib" windows
may choose thresholds, role "test" windows only check them.

Windows are cut exactly as pipeline.build does (normalise, 400/50 windows, at most 2 random
windows per document, >= 40 words, case-insensitive duplicates of any main-table window
dropped) and scored with the ModernBERT fine-tune named by --calibration (sha256-checked) and
the heuristic baseline. Output: <DATASETS>/threshold_pool/drlx_extra.parquet (with text; SSD
only, never git).
"""
from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pandas as pd

from .build import _hash
from .heuristic import heuristic
from .paths import DATASETS, DOCS, PUBLISHED, SSD, WINDOWS, setup_hf_env
from .splits import assign
from .textnorm import normalise, windows
from .train import ood_role

OUT = DATASETS / "threshold_pool" / "drlx_extra.parquet"
MAX_WIN = 2


def build_windows() -> pd.DataFrame:
    docs = pd.read_parquet(DOCS / "detectrl_x.parquet")
    docs["split"] = assign(docs)
    main = pd.read_parquet(WINDOWS / "windows.parquet", columns=["doc_id", "group_id", "text"])
    h = docs[(docs.label == 0) & (docs.attack == "none") & (docs.split == "unseen_domain")
             & ~docs.doc_id.isin(main.doc_id) & ~docs.group_id.isin(main.group_id)]
    seen = set(main.text.str.lower().map(_hash))
    rows = []
    for d in h.itertuples(index=False):
        ws = windows(normalise(d.text), already_normalised=True)
        if len(ws) > MAX_WIN:
            sel = np.random.default_rng(int(_hash(d.doc_id)[:8], 16)).choice(
                len(ws), MAX_WIN, replace=False)
            ws = [ws[i] for i in sorted(sel)]
        for w in ws:
            if w.n_words < 40 or _hash(w.text.lower()) in seen:
                continue
            rows.append((f"{d.doc_id}#{w.index}", d.doc_id, d.group_id, d.domain,
                         ood_role(d.group_id), w.n_words, w.text))
    out = pd.DataFrame(rows, columns=["win_id", "doc_id", "group_id", "domain", "role",
                                      "n_words", "text"])
    return out.drop_duplicates("text").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", default="2026.12.2")
    a = ap.parse_args()
    setup_hf_env()
    from .bench.score import Calibration, ModelFeatures
    w = build_windows()
    print(f"[broad] {len(w)} windows from {w.doc_id.nunique()} docs; "
          f"{w.groupby(['role', 'domain']).size().to_dict()}", flush=True)
    feats = ModelFeatures(Calibration(PUBLISHED / a.calibration), SSD, gpt2=False)
    w["logit"] = feats(w.text.tolist())["logit"].values
    w["mb_sha256"] = feats.mb_source["sha256"] or ""   # whose logits these are (see train.py)
    h = np.array([heuristic(t) for t in w.text.values])
    w["heuristic"], w["heuristic_weight"] = h[:, 0], h[:, 1]
    w["label"], w["source"], w["attack"] = 0, "detectrl_x", "none"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    w.to_parquet(OUT, index=False)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"[broad] wrote {OUT} ({sha[:12]})", flush=True)


if __name__ == "__main__":
    main()
