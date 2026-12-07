"""Download and load the public benchmarks into one table.

Every loader returns a DataFrame with the columns in COLS:
    bench        raid_test | raid_slice | mage | detectrl
    text_id      unique within the bench (RAID: its uuid; others: file + row)
    text         the raw text as published (normalised later by the app's own code)
    label        1 = AI, 0 = human, -1 = unknown (RAID test: labels are hidden)
    generator    the benchmark's generator name ("human" for human rows, "" if unknown)
    domain       the benchmark's domain / genre ("" if unknown)
    attack       "none" for clean text, else the benchmark's attack / rewrite name
    subset       finer grouping: RAID decoding+penalty, MAGE file, DetectRL file
    bench_split  the benchmark's own split name

Sources are pinned (see SOURCES); `cache` is any local directory (the Modal volume in a
Modal run, `<SSD>/bench_cache` locally). Nothing here reads our own corpora.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["bench", "text_id", "text", "label", "generator", "domain", "attack", "subset",
        "bench_split"]
SEED = 13

SOURCES = {
    "raid": {"repo_id": "liamdugan/raid", "revision": "865cac74188466cb0c3b7574a10204007b57a459",
             "licence": "MIT", "url": "https://huggingface.co/datasets/liamdugan/raid"},
    # the Hub's auto-converted parquet of train.csv (partial: 10 files, 2,270,000 rows), so a
    # labelled slice needs 2.4 GB instead of the 11.8 GB CSV; its commit is recorded at download
    "raid_parquet": {"repo_id": "liamdugan/raid", "revision": "refs/convert/parquet",
                     "files": [f"raid/partial-train/{i:04d}.parquet" for i in range(10)]},
    "mage": {"repo_id": "yaful/MAGE", "revision": "342663f0a2b775455c023f5d36a1341ff0ec5402",
             "licence": "Apache-2.0", "url": "https://huggingface.co/datasets/yaful/MAGE"},
    "detectrl": {"repo": "NLP2CT/DetectRL", "commit": "3472f0ae3cc81133c821e901f6d5c8f79c60dd23",
                 "licence": "none stated (no LICENSE file in the repository)",
                 "url": "https://github.com/NLP2CT/DetectRL"},
}

MAGE_FILES = {"test": "test.csv", "ood_gpt4": "test_ood_set_gpt.csv",
              "ood_gpt4_para": "test_ood_set_gpt_para.csv"}

# Every *_test.json under Benchmark/Benchmark_Data at the pinned commit (the Tasks/ folder holds
# copies of these). A text can appear in several files; it is scored once (score.py dedups).
DETECTRL_FILES = [
    "Data_Mixing/data_mixing_attacks_test.json", "Data_Mixing/llm_centered_mixing_test.json",
    "Data_Mixing/multi_llm_mixing_test.json",
    "Data_Mixing_Human/data_mixing_attacks_test.json",
    "Data_Mixing_Human/human_centered_mixing_test.json",
    "Data_Mixing_Human/multi_human_mixing_test.json",
    "Direct_Prompt/direct_prompt_test.json",
    "Multi_Domain/multi_domains_arxiv_test.json",
    "Multi_Domain/multi_domains_writing_prompt_test.json",
    "Multi_Domain/multi_domains_xsum_test.json", "Multi_Domain/multi_domains_yelp_review_test.json",
    "Multi_LLM/multi_llms_ChatGPT_test.json", "Multi_LLM/multi_llms_Claude-instant_test.json",
    "Multi_LLM/multi_llms_Google-PaLM_test.json", "Multi_LLM/multi_llms_Llama-2-70b_test.json",
    "Paraphrase_Attacks/paraphrase_attacks_llm_test.json",
    "Paraphrase_Attacks/paraphrase_back_translation_llm_test.json",
    "Paraphrase_Attacks/paraphrase_dipper_llm_test.json",
    "Paraphrase_Attacks/paraphrase_polish_llm_test.json",
    "Paraphrase_Attacks_Human/paraphrase_attacks_human_test.json",
    "Paraphrase_Attacks_Human/paraphrase_back_translation_human_test.json",
    "Paraphrase_Attacks_Human/paraphrase_dipper_human_test.json",
    "Paraphrase_Attacks_Human/paraphrase_polish_human_test.json",
    "Perturbation_Attacks/perturbation_attacks_llm_test.json",
    "Perturbation_Attacks/perturbation_character_llm_test.json",
    "Perturbation_Attacks/perturbation_sent_llm_test.json",
    "Perturbation_Attacks/perturbation_word_llm_test.json",
    "Perturbation_Attacks_Human/perturbation_attacks_human_test.json",
    "Perturbation_Attacks_Human/perturbation_character_human_test.json",
    "Perturbation_Attacks_Human/perturbation_sent_human_test.json",
    "Perturbation_Attacks_Human/perturbation_word_human_test.json",
    "Prompt_Attacks/prompt_ICO_llm_test.json", "Prompt_Attacks/prompt_attacks_llm_test.json",
    "Prompt_Attacks/prompt_few_shot_llm_test.json",
] + [f"Varying_Length/cross_length_{n}_test.json" for n in range(20, 361, 20)]

# DetectRL human rows carry their source genre in data_type
DETECTRL_DOMAIN = {"abstract": "arxiv", "document": "xsum", "story": "writing_prompt",
                   "content": "yelp_review"}
DETECTRL_FILE_DOMAIN = {"multi_domains_arxiv": "arxiv", "multi_domains_xsum": "xsum",
                        "multi_domains_writing_prompt": "writing_prompt",
                        "multi_domains_yelp_review": "yelp_review"}
BENCHES = ("raid_test", "raid_slice", "mage", "detectrl")


# ---------------------------------------------------------------------------------- download
def _hf(repo_id: str, filename: str, revision: str, cache: Path) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision,
                                cache_dir=str(cache / "hf")))


def _github(path: str, cache: Path) -> Path:
    s = SOURCES["detectrl"]
    out = cache / "detectrl" / s["commit"] / path
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/Benchmark/Benchmark_Data/{path}"
        tmp = out.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.rename(out)
    return out


def raid_parquet_commit() -> str:
    from huggingface_hub import HfApi

    s = SOURCES["raid_parquet"]
    return HfApi().dataset_info(s["repo_id"], revision=s["revision"]).sha


# ---------------------------------------------------------------------------------- loaders
def _base_split(group_id: str) -> str:
    """pipeline.splits.base_split (a pure hash of the id; reads none of our corpora)."""
    from ..splits import base_split

    return base_split(group_id)


def raid_test(cache: Path, sample: int | None = None) -> pd.DataFrame:
    """RAID test set (672,000 rows; id + generation only, labels hidden)."""
    s = SOURCES["raid"]
    p = _hf(s["repo_id"], "test.csv", s["revision"], cache)
    d = pd.read_csv(p, usecols=["id", "generation"], dtype=str, keep_default_na=False)
    if sample:
        d = d.sample(min(sample, len(d)), random_state=SEED)
    return pd.DataFrame({"bench": "raid_test", "text_id": d.id, "text": d.generation,
                         "label": -1, "generator": "", "domain": "", "attack": "",
                         "subset": "", "bench_split": "test"})[COLS]


def raid_slice(cache: Path, n: int = 100_000, files: int = 10,
               sample: int | None = None) -> pd.DataFrame:
    """A labelled slice of RAID train that our detectors never trained or calibrated on.

    Our corpus used RAID train's `abstracts` domain only (pipeline.extract.raid), split by
    source_id hash (pipeline.splits). Abstracts rows are kept here only when their source is in
    our *test* base split; every other domain is unseen. Sampling is stratified by domain:
    about n // 4 humans (half clean, half attacked) and the rest AI rows, equal per domain.
    """
    import pyarrow.parquet as pq

    s = SOURCES["raid_parquet"]
    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
            "generation"]
    n = sample or n
    rng = np.random.default_rng(SEED)

    def take(df: pd.DataFrame, k: int) -> pd.DataFrame:
        return df.iloc[rng.permutation(len(df))[:k]]

    def strat(df: pd.DataFrame, keys, k: int) -> pd.DataFrame:
        parts = [take(g, k) for _, g in df.groupby(keys)]
        return pd.concat(parts) if parts else df.iloc[:0]

    # stratified by domain (RAID's files are ordered, file 0000 is all abstracts); humans:
    # half clean, half attacked, so benchmark thresholds rest on enough clean humans
    hum, ai = [], []
    for fn in s["files"][:files]:   # file by file, so memory stays at one file (~240 MB)
        t = pq.read_table(_hf(s["repo_id"], fn, s["revision"], cache), columns=cols).to_pandas()
        ours = np.array([d == "abstracts" and _base_split(f"raid:{g}") != "test"
                         for d, g in zip(t.domain, t.source_id)], dtype=bool)
        t = t[~ours]
        h = t[t.model == "human"]
        hum.append(strat(h, ["domain", h.attack == "none"], n // 4))   # some files have no humans
        a = t[t.model != "human"]
        ai.append(strat(a, "domain", n))
    hum, ai = pd.concat(hum), pd.concat(ai)
    doms = sorted(set(hum.domain) | set(ai.domain))
    n_h = n // 4
    hum = strat(hum, ["domain", hum.attack == "none"], max(1, n_h // (2 * len(doms))))
    ai = strat(ai, "domain", max(1, (n - len(hum)) // len(doms)))
    d = pd.concat([hum, ai])
    dec = d.decoding.fillna("").astype(str) + np.where(d.repetition_penalty.astype(str) == "yes",
                                                        "+rep", "")
    return pd.DataFrame({"bench": "raid_slice", "text_id": d.id, "text": d.generation,
                         "label": (d.model != "human").astype(int), "generator": d.model,
                         "domain": d.domain, "attack": d.attack.fillna("none"),
                         "subset": dec, "bench_split": "train"})[COLS]


def _mage_parse(d: pd.DataFrame) -> pd.DataFrame:
    # MAGE's label is authoritative: 1 = human. "*_human_para" is machine-rewritten human text
    human = d.label.astype(int) == 1
    dom = d.src.str.replace(r"_(human_para|human|machine_.*|gpt4.*)$", "", regex=True)
    gen = d.src.str.extract(r"_machine_[a-z]+_(.*)$")[0]
    gen = gen.fillna(d.src.str.extract(r"_(gpt4.*|human_para)$")[0]).fillna("")
    style = d.src.str.extract(r"_machine_([a-z]+)_")[0].fillna("")
    return d.assign(human=human, dom=dom, gen=np.where(human, "human", gen), style=style)


def mage(cache: Path, sample: int | None = None) -> pd.DataFrame:
    """MAGE test (60,743 rows) + its two OOD testbeds. Only the test files: MAGE train/valid
    are in our training and calibration data (pipeline.splits maps train->train, valid->calib)."""
    s = SOURCES["mage"]
    out = []
    for split, fn in MAGE_FILES.items():
        d = pd.read_csv(_hf(s["repo_id"], fn, s["revision"], cache), encoding="utf-8-sig",
                        dtype={"text": str, "src": str}, keep_default_na=False)
        d = _mage_parse(d)
        if split == "ood_gpt4_para":   # its human rows repeat ood_gpt4's
            d = d[~d.human]
        attack = "paraphrase_gpt35" if split == "ood_gpt4_para" else "none"
        out.append(pd.DataFrame({
            "bench": "mage", "text_id": [f"{split}:{i}" for i in d.index], "text": d.text,
            "label": (~d.human).astype(int), "generator": d.gen, "domain": d.dom,
            "attack": attack, "subset": np.where(d.human, split, split + ":" + d["style"]),
            "bench_split": split}))
    d = pd.concat(out, ignore_index=True)[COLS]
    return d.sample(min(sample, len(d)), random_state=SEED) if sample else d


def detectrl(cache: Path, sample: int | None = None) -> pd.DataFrame:
    """Every DetectRL test file (pinned commit). generator = llm_type; attack = data_type for AI
    rows ("direct_prompt" = clean); human rows' data_type names their source genre."""
    out = []
    for path in DETECTRL_FILES:
        rows = json.loads(_github(path, cache).read_text())
        d = pd.DataFrame(rows)
        stem = path.split("/")[-1].removesuffix("_test.json")
        human = d.label.astype(str).str.lower().eq("human")
        dt = d.data_type.astype(str)
        is_genre = dt.isin(DETECTRL_DOMAIN)
        dom = dt.map(DETECTRL_DOMAIN).fillna(DETECTRL_FILE_DOMAIN.get(stem, ""))
        attack = np.where(is_genre | (dt == "direct_prompt"), "none", dt)
        gen = d.get("llm_type", pd.Series("", index=d.index)).fillna("").astype(str)
        out.append(pd.DataFrame({
            "bench": "detectrl", "text_id": [f"{path.split('/')[0]}/{stem}:{i}" for i in d.index],
            "text": d.text.astype(str), "label": (~human).astype(int),
            "generator": np.where(human, "human", gen), "domain": dom, "attack": attack,
            "subset": f"{path.split('/')[0]}/{stem}", "bench_split": "test"}))
    d = pd.concat(out, ignore_index=True)[COLS]
    return d.sample(min(sample, len(d)), random_state=SEED) if sample else d


LOADERS = {"raid_test": raid_test, "raid_slice": raid_slice, "mage": mage, "detectrl": detectrl}


def load(bench: str, cache: Path, sample: int | None = None, **kw) -> pd.DataFrame:
    d = LOADERS[bench](cache, sample=sample, **kw)
    assert d.text_id.is_unique, bench
    d["text"] = d.text.fillna("").astype(str)
    d["text_sha1"] = [hashlib.sha1(t.encode()).hexdigest()[:16] for t in d.text]
    return d.reset_index(drop=True)


def provenance() -> dict:
    p = {k: {kk: vv for kk, vv in v.items() if kk != "files"} for k, v in SOURCES.items()}
    p["detectrl"]["files"] = len(DETECTRL_FILES)
    return p
