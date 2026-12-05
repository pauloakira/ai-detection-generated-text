"""Write manifests/provenance.json: what was downloaded, from where, under which licence,
when, with which checksums, and what derived files it produced.

    python -m pipeline.manifest
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .paths import DOCS, MANIFESTS, RAW

SKIPPED = [
    {"name": "M4GT-Bench", "url": "https://github.com/mbzuai-nlp/M4GT-Bench",
     "reason": "Not on the Hugging Face Hub (no dataset id found by search on 2026-12-01); "
               "distributed via GitHub/Google Drive. Not fetched."},
    {"name": "DetectRL (NeurIPS 2024 D&B)", "url": "https://github.com/NLP2CT/DetectRL",
     "reason": "Not on the Hub; the same group's DetectRL-X (MIT, on the Hub) was used instead."},
    {"name": "RAID train.csv / extra.csv (full)", "url": "https://huggingface.co/datasets/liamdugan/raid",
     "reason": "11.8 GB + 3.7 GB; only the 'abstracts' domain is academic. The Hub's parquet "
               "conversion files 0000-0002 (644 MB) contain every abstracts row."},
    {"name": "RAID test.csv", "url": "https://huggingface.co/datasets/liamdugan/raid",
     "reason": "Unlabelled (leaderboard set); useless for calibration."},
    {"name": "English PhD theses, full text", "url": "",
     "reason": "No openly licensed bulk corpus of English thesis full texts found on the Hub. "
               "bjoernp/nationalbibliothek_dissertations_german_cc0 is gated (manual approval) "
               "and German. Substitute: peS2o open-access full-text papers + English abstracts "
               "of French PhD theses (CC-BY-4.0)."},
    {"name": "NicolaiSivesind/human-vs-machine", "url": "https://huggingface.co/datasets/NicolaiSivesind/human-vs-machine",
     "reason": "Gated (licence acceptance required). Skipped."},
    {"name": "Ghostbuster data mirrors (e.g. TheItCrOw/Ghostbuster)", "url": "https://huggingface.co/datasets/TheItCrOw/Ghostbuster",
     "reason": "No licence stated on the Hub mirrors. Skipped."},
    {"name": "allenai/peS2o (full, 308 GB)", "url": "https://huggingface.co/datasets/allenai/peS2o",
     "reason": "Too large; the Common Pile openly-licensed subset (2 shards, 1.27 GB) suffices."},
]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    dl = json.loads((MANIFESTS / "downloads.json").read_text())
    sources = {}
    total = 0
    for name, s in dl.items():
        e = {k: v for k, v in s.items() if k not in ("local", "files")}
        if "files" in s:
            e["files"] = [{k: v for k, v in f.items() if k != "local"} for f in s["files"]]
            total += sum(f["bytes"] or 0 for f in s["files"])
        else:
            total += s.get("bytes", 0)
        sources[name] = e
    derived = {}
    for p in sorted(list(DOCS.glob("*.parquet")) + list(RAW.glob("localgen_*.parquet"))):
        d = pd.read_parquet(p)
        info = {"path": str(p.relative_to(DOCS.parent)), "sha256": sha256(p),
                "bytes": p.stat().st_size, "rows": len(d)}
        if {"label", "attack"} <= set(d.columns):
            info["rows_by_label_attack"] = {f"{k[0]}|{k[1]}": int(v) for k, v in
                                            d.groupby(["label", "attack"]).size().items()}
        if "domain" in d.columns and d.domain.nunique() < 40:
            info["rows_by_domain"] = {k: int(v) for k, v in d.domain.value_counts().items()}
        derived[p.name] = info
    out = {
        "note": "Raw files live on the external SSD (<SSD>/hf_cache and <SSD>/datasets); "
                "nothing here is committed except this manifest. sha256 of raw files = Hub LFS "
                "oid as listed by the Hub; the local copies were NOT re-hashed. sha256 of "
                "derived files was computed locally.",
        "download_bytes_total": total,
        "sources": sources,
        "derived": derived,
        "skipped": SKIPPED,
    }
    (MANIFESTS / "provenance.json").write_text(json.dumps(out, indent=2))
    print(f"[manifest] {len(sources)} sources, {total / 1e9:.2f} GB downloaded, "
          f"{len(derived)} derived files")


if __name__ == "__main__":
    main()
