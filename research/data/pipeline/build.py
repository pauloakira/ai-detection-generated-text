"""Step 2a: documents -> normalised windows with split assignment and deduplication.

    python -m pipeline.build

Writes WINDOWS/windows.parquet with one row per window:
    win_id, doc_id, source, domain, academic, label, generator, attack, group_id, split,
    year, win_index, start_word, n_words, text (normalised window text)
and manifests/windows_summary.json (counts per split / source / label).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .paths import DOCS, MANIFESTS, WINDOWS, ensure_dirs
from .splits import assign
from .textnorm import normalise, windows

SEED = 13
SOURCES = ["pes2o", "pes2o_x", "theses_fr", "localgen", "acad2", "informal", "raid", "mage",
           "detectrl_x"]  # dedup priority
MAX_WINDOWS = {"pes2o": 4, "pes2o_x": 4}  # random windows per long human paper (compute budget)
DEFAULT_MAX_WINDOWS = 2
# per-(split, source, domain, label) caps on documents, to keep feature extraction bounded
DOC_CAPS = {
    ("unseen_domain", "detectrl_x"): 300,
    ("adversarial", "detectrl_x"): 1300,
}


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def main() -> None:
    ensure_dirs()
    docs = pd.concat([pd.read_parquet(DOCS / f"{s}.parquet") for s in SOURCES
                      if (DOCS / f"{s}.parquet").exists()], ignore_index=True)
    # academic2 documents that overlap a benchmark text (pipeline.academic2 leakcheck) never
    # enter the corpus, so the benchmarks stay an independent test
    ov = DOCS.parent / "academic2" / "bench_overlap.parquet"
    if ov.exists():
        drop = set(pd.read_parquet(ov).doc_id)
        print(f"[build] dropping {len(drop)} academic2 docs that overlap benchmark texts")
        docs = docs[~docs.doc_id.isin(drop)]
    docs["split"] = assign(docs)
    docs = docs[docs.split != "drop"]
    # DetectRL-X adversarial: academic domain only
    docs = docs[~((docs.source == "detectrl_x") & (docs.split == "adversarial") & ~docs.academic)]

    # order-independent pseudo-random key, so adding a source never reshuffles the others
    docs = docs.assign(r=docs.doc_id.map(lambda x: int(_hash(f"{SEED}:{x}")[:12], 16)))
    docs = docs.sort_values("r")
    keep = []
    for (split, src, dom, lab, att), g in docs.groupby(
            ["split", "source", "domain", "label", "attack"], sort=False):
        keep.append(g.head(DOC_CAPS.get((split, src), len(g))))
    docs = pd.concat(keep)

    print(f"[build] normalising {len(docs)} docs", flush=True)
    docs["norm"] = docs.text.map(normalise)
    docs["h"] = docs.norm.str.lower().map(_hash)
    docs["prio"] = docs.source.map({s: i for i, s in enumerate(SOURCES)})
    before = len(docs)
    # dedupe clean documents; attacked copies are kept even when normalisation turns them
    # back into the clean text (that is the measured effect of the normaliser)
    clean = docs[docs.attack == "none"].sort_values(["prio", "r"]).drop_duplicates("h")
    docs = pd.concat([clean, docs[docs.attack != "none"]])
    print(f"[build] exact-duplicate docs removed: {before - len(docs)}", flush=True)

    rows = []
    for d in docs.itertuples(index=False):
        ws = windows(d.norm, already_normalised=True)
        cap = MAX_WINDOWS.get(d.source, DEFAULT_MAX_WINDOWS)
        if len(ws) > cap:
            sel = np.random.default_rng(int(_hash(d.doc_id)[:8], 16)).choice(
                len(ws), cap, replace=False)
            ws = [ws[i] for i in sorted(sel)]
        for w in ws:
            if w.n_words < 40:
                continue
            rows.append((d.doc_id, d.source, d.domain, bool(d.academic), int(d.label),
                         d.generator, d.attack, d.group_id, d.split, int(d.year), w.index,
                         w.start_word, w.n_words, w.text))
    win = pd.DataFrame(rows, columns=["doc_id", "source", "domain", "academic", "label",
                                      "generator", "attack", "group_id", "split", "year",
                                      "win_index", "start_word", "n_words", "text"])
    win["h"] = win.text.str.lower().map(_hash)
    before = len(win)
    win = pd.concat([win[win.attack == "none"].drop_duplicates("h"), win[win.attack != "none"]])
    print(f"[build] duplicate windows removed: {before - len(win)}", flush=True)
    # a window may not appear (case-insensitively) in two different splits
    win["win_id"] = win.doc_id + "#" + win.win_index.astype(str)
    win = win.drop(columns="h").reset_index(drop=True)
    win.to_parquet(WINDOWS / "windows.parquet", index=False, compression="zstd")

    summ = {
        "n_windows": len(win), "n_docs": int(win.doc_id.nunique()),
        "by_split_label": {f"{k[0]}|{k[1]}": int(v) for k, v in
                           win.groupby(["split", "label"]).size().items()},
        "by_split_source_label": {f"{k[0]}|{k[1]}|{k[2]}": int(v) for k, v in
                                  win.groupby(["split", "source", "label"]).size().items()},
        "docs_by_split_source_label": {f"{k[0]}|{k[1]}|{k[2]}": int(v) for k, v in
                                       win.groupby(["split", "source", "label"]).doc_id
                                       .nunique().items()},
        "full_length_windows": int((win.n_words == 400).sum()),
    }
    (MANIFESTS / "windows_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ["by_split_label"], indent=1))
    # leakage guard: no group in two of train / calib / test
    g = win[win.split.isin(["train", "calib", "test"])].groupby("group_id").split.nunique()
    assert (g <= 1).all(), "group leakage across train/calib/test"


if __name__ == "__main__":
    main()
