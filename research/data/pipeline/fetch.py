"""Step 1a: download raw corpora and record provenance.

Only sources with a clear open licence and no gate are fetched. Each file's LFS sha256 (from
the Hub) is recorded; the download itself is verified against it by huggingface_hub.

    python -m pipeline.fetch            # downloads everything in SOURCES
"""
from __future__ import annotations

import datetime as dt
import json
import sys

from .paths import MANIFESTS, ensure_dirs, setup_hf_env

SOURCES: list[dict] = [
    {
        "name": "raid_abstracts",
        "repo_id": "liamdugan/raid",
        "revision": "refs/convert/parquet",
        "files": ["raid/partial-train/0000.parquet", "raid/partial-train/0001.parquet",
                  "raid/partial-train/0002.parquet"],
        "url": "https://huggingface.co/datasets/liamdugan/raid",
        "licence": "MIT",
        "role": "AI + human counterparts, arXiv abstracts domain, 11 generators, attacks",
        "note": "Hub auto-converted parquet of train.csv; files 0000-0002 hold every 'abstracts' row "
                "(row-group statistics checked). The 11.8 GB CSV was not downloaded.",
    },
    {
        "name": "mage",
        "repo_id": "yaful/MAGE",
        "revision": "main",
        "files": ["train.csv", "valid.csv", "test.csv", "test_ood_set_gpt.csv",
                  "test_ood_set_gpt_para.csv"],
        "url": "https://huggingface.co/datasets/yaful/MAGE",
        "licence": "Apache-2.0",
        "role": "AI + human, 10 domains incl. sci_gen, 27 generators; OOD GPT-4 and paraphrase sets",
    },
    {
        "name": "detectrl_x",
        "repo_id": "WUJUNCHAO/DetectRL-X",
        "revision": "main",
        "files": ["Binary/binary_general_open.json", "Binary/binary_decoder_paraphrasing_open.json",
                  "Binary/binary_polishing_open.json"],
        "url": "https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X",
        "licence": "MIT",
        "role": "Held-out modern generators (DeepSeek-V3, Gemini-2.5-Flash, GPT-4o, Qwen-Max), "
                "paraphrase and polishing attacks; English rows only are kept",
    },
    {
        "name": "pes2o",
        "repo_id": "common-pile/peS2o_filtered",
        "revision": "main",
        "files": ["peS2o-0000.json.gz", "peS2o-0001.json.gz"],
        "url": "https://huggingface.co/datasets/common-pile/peS2o_filtered",
        "licence": "ODC-By (collection); per-document open licence (CC-BY etc.) in metadata.license",
        "role": "Human academic full text (open-access papers), filtered to created < 2022-11-01",
    },
    {
        "name": "theses_fr",
        "repo_id": "Zenodo-ML/Doctoral-Theses-France-1985-2025-19453191",
        "revision": "main",
        "files": ["theses-dataset-v1.0.0.parquet"],
        "url": "https://huggingface.co/datasets/Zenodo-ML/Doctoral-Theses-France-1985-2025-19453191",
        "licence": "CC-BY-4.0 (original Zenodo licence)",
        "role": "Human thesis abstracts (English-language abstracts of PhD theses defended in "
                "France before 2022); only abstract text, year and discipline are kept",
    },
]

MODEL_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "merges.txt", "vocab*"]
MODELS: list[dict] = [
    {
        "name": "gen_qwen2.5-1.5b-instruct",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct",
        "licence": "Apache-2.0",
        "role": "Local generator of long-form academic AI text (training generator)",
    },
    {
        "name": "gen_phi-3.5-mini-instruct",
        "repo_id": "microsoft/Phi-3.5-mini-instruct",
        "url": "https://huggingface.co/microsoft/Phi-3.5-mini-instruct",
        "licence": "MIT",
        "role": "Local generator of long-form academic AI text (held out: unseen-generator test only)",
    },
]

SKIPPED: list[dict] = []  # filled in by hand in manifests/provenance.json (see README)


def main(names: list[str]) -> None:
    setup_hf_env(offline=False)
    ensure_dirs()
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    out_path = MANIFESTS / "downloads.json"
    manifest = json.loads(out_path.read_text()) if out_path.exists() else {}
    for src in SOURCES:
        if names and src["name"] not in names:
            continue
        info = api.dataset_info(src["repo_id"], revision=src["revision"], files_metadata=True)
        meta = {s.rfilename: s for s in info.siblings}
        files = []
        for fn in src["files"]:
            p = hf_hub_download(src["repo_id"], fn, repo_type="dataset", revision=src["revision"])
            s = meta[fn]
            files.append({
                "file": fn,
                "bytes": s.size,
                "sha256": s.lfs.sha256 if s.lfs else None,
                "local": p,
            })
            print(f"[fetch] {src['name']}: {fn} ({(s.size or 0)/1e6:.0f} MB)", flush=True)
        manifest[src["name"]] = {
            **{k: v for k, v in src.items() if k != "files"},
            "commit": info.sha,
            "fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "files": files,
        }
        out_path.write_text(json.dumps(manifest, indent=2))
    from huggingface_hub import snapshot_download

    for mod in MODELS:
        if names and mod["name"] not in names:
            continue
        info = api.model_info(mod["repo_id"], files_metadata=True)
        path = snapshot_download(mod["repo_id"], revision=info.sha, allow_patterns=MODEL_PATTERNS)
        size = sum(s.size or 0 for s in info.siblings
                   if s.rfilename.endswith((".json", ".safetensors", ".txt", ".model", ".py")))
        print(f"[fetch] model {mod['repo_id']} ({size/1e9:.2f} GB)", flush=True)
        manifest[mod["name"]] = {
            **mod, "kind": "model", "commit": info.sha, "bytes": size, "local": path,
            "fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        out_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
