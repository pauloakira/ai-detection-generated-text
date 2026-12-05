"""Step 1b: turn raw downloads into one compact parquet per source with a unified schema.

Unified document schema (DOCS/<source>.parquet):
    doc_id     str   unique across all sources
    source     str   raid | mage | detectrl_x | pes2o | theses_fr | localgen
    domain     str   e.g. arxiv_abstracts, sci_gen, pes2o:<field>, thesis_abstracts, mage:yelp
    academic   bool  academic register (the app's target input)
    label      int   0 human, 1 AI
    generator  str   "human" or model name
    attack     str   "none" or attack name
    group_id   str   documents that must land in the same split (shared human source/prompt)
    bench_split str  split given by the benchmark ("" if none)
    year       int   publication / defence year, -1 if unknown
    text       str   raw text (normalised later, at windowing time)

    python -m pipeline.extract [source ...]
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from .paths import DOCS, MANIFESTS, ensure_dirs

SEED = 13
COLS = ["doc_id", "source", "domain", "academic", "label", "generator", "attack", "group_id",
        "bench_split", "year", "text"]

RAID_ATTACKS = ["homoglyph", "zero_width_space", "synonym", "paraphrase",
                "perplexity_misspelling", "whitespace", "article_deletion", "upper_lower"]
PES2O_CUTOFF = "2022-11-01"
# MAGE genres used as the human side of the informal AI class (pre-2023 sources: Reddit ELI5,
# CMV, WritingPrompts, TL;DR; Yelp reviews; ROCStories). They leave the unseen-domain pool.
MAGE_INFORMAL = ["eli5", "cmv", "wp", "tldr", "yelp", "roct"]
INFORMAL_HUMANS = {"train": 1200, "valid": 600, "test": 600}  # per MAGE split, all 6 genres
BANDS = [0, 80, 150, 250, 450]  # word-count bands for length matching (> 450 not sampled)


def strip_md(s: pd.Series) -> pd.Series:
    """Remove chat-model formatting (bold, headings, bullets, e-mail subject lines); keep words."""
    return (s.str.replace(r"\*\*|__", "", regex=True)
            .str.replace(r"(?m)^\s*#+\s*", "", regex=True)
            .str.replace(r"(?m)^\s*(?:[-*\u2022]|\d+[.)])\s+", "", regex=True)
            .str.replace(r"(?m)^\s*Subject:.*$", "", regex=True))


def _informal_band_shares() -> np.ndarray:
    from .paths import RAW
    d = pd.concat([pd.read_parquet(p) for p in RAW.glob("informal_*.parquet")])
    n = strip_md(d.text).str.split().str.len().clip(upper=BANDS[-1])
    return pd.cut(n, BANDS).value_counts(normalize=True, sort=False).values


def _local(name: str) -> list[str]:
    m = json.loads((MANIFESTS / "downloads.json").read_text())
    return [f["local"] for f in m[name]["files"]]


def _h(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def _finish(df: pd.DataFrame, name: str) -> pd.DataFrame:
    df = df[COLS].copy()
    df["text"] = df["text"].astype(str)
    df = df[df.text.str.split().str.len() >= 40]
    assert df.doc_id.is_unique, name
    df.to_parquet(DOCS / f"{name}.parquet", index=False, compression="zstd")
    print(f"[extract] {name}: {len(df)} docs\n{df.groupby(['label', 'attack']).size()}", flush=True)
    return df


def raid() -> pd.DataFrame:
    import pyarrow.parquet as pq

    cols = ["id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain",
            "generation"]
    t = pd.concat([pq.read_table(p, columns=cols).to_pandas() for p in _local("raid_abstracts")])
    t = t[t.domain == "abstracts"]
    rng = np.random.default_rng(SEED)
    t["r"] = rng.random(len(t))
    # one row per (source, generator) for the clean set: random decoding / repetition setting
    clean = t[t.attack == "none"].sort_values("r").groupby(["source_id", "model"]).head(1)
    # attacked rows: per (source, attack) the human text plus two random generators
    att = t[t.attack.isin(RAID_ATTACKS)]
    # a human text rewritten by a paraphrase model is not a valid human negative
    att = att[~((att.model == "human") & (att.attack == "paraphrase"))]
    gen_pick = (att[att.model != "human"][["source_id", "model"]].drop_duplicates()
                .assign(r=lambda d: rng.random(len(d))).sort_values("r")
                .groupby("source_id").head(2)[["source_id", "model"]])
    att = pd.concat([att[att.model == "human"],
                     att.merge(gen_pick, on=["source_id", "model"])])
    att = att.sort_values("r").groupby(["source_id", "model", "attack"]).head(1)
    df = pd.concat([clean, att])
    out = pd.DataFrame({
        "doc_id": "raid:" + df.id + ":" + df.attack,
        "source": "raid", "domain": "arxiv_abstracts", "academic": True,
        "label": (df.model != "human").astype(int), "generator": df.model,
        "attack": df.attack, "group_id": "raid:" + df.source_id, "bench_split": "",
        "year": -1, "text": df.generation,
    })
    return _finish(out, "raid")


def mage() -> pd.DataFrame:
    files = dict(zip(["train", "valid", "test", "ood_gpt4", "ood_gpt4_para"], _local("mage")))
    rng = np.random.default_rng(SEED)
    shares = _informal_band_shares()
    parts = []
    for split, path in files.items():
        d = pd.read_csv(path)
        # MAGE's own label is authoritative (1 = human). "*_human_para" is human text
        # rewritten by a machine, which MAGE labels machine: never infer it from the name.
        d["human"] = d.label == 1
        if split == "ood_gpt4_para":  # its humans are the clean ood_gpt4 humans again
            d = d[~d.human]
        dom = d.src.str.replace(r"_(human_para|human|machine_.*|gpt4.*)$", "", regex=True)
        gen = d.src.str.extract(r"_machine_[a-z]+_(.*)$")[0]
        gen = gen.fillna(d.src.str.extract(r"_(gpt4.*|human_para)$")[0]).fillna("human")
        d = d.assign(dom=dom, gen=np.where(d.human, "human", gen))
        if split in ("train", "valid", "test"):
            sci = d[d.dom == "sci_gen"]
            cap = {"train": 6000, "valid": 2000, "test": 2000}[split]
            sci = sci.sample(min(cap, len(sci)), random_state=SEED)
            keep = [sci]
            # informal human text, length-matched to the informal AI class
            h = d[d.human & d.dom.isin(MAGE_INFORMAL)]
            h = h.assign(band=pd.cut(h.text.str.split().str.len(), BANDS))
            per = INFORMAL_HUMANS[split] / len(MAGE_INFORMAL)
            for (dm, b), g in h.groupby(["dom", "band"], observed=True):
                share = shares[list(h.band.cat.categories).index(b)]
                keep.append(g.sample(min(len(g), int(round(per * share))), random_state=SEED))
            if split == "test":  # unseen-domain pool: the other non-academic genres
                other = d[(d.dom != "sci_gen") & ~(d.human & d.dom.isin(MAGE_INFORMAL))]
                keep.append(other.sample(frac=1.0, random_state=SEED)
                            .groupby(["dom", "human"]).head(150))
            d = pd.concat(keep)
        attack = "paraphrase_gpt35" if split == "ood_gpt4_para" else "none"
        parts.append(pd.DataFrame({
            "doc_id": [f"mage:{split}:{i}" for i in d.index],
            "source": "mage", "domain": "mage:" + d.dom, "academic": d.dom == "sci_gen",
            "label": (~d.human.astype(bool)).astype(int), "generator": d.gen, "attack": attack,
            "group_id": [f"mage:{split}:{i}" for i in d.index], "bench_split": split,
            "year": -1, "text": d.text,
        }))
    del rng
    return _finish(pd.concat(parts), "mage")


def detectrl_x() -> pd.DataFrame:
    attack_of = {"general": "none", "decoder_paraphrasing": "paraphrase_decoder",
                 "polishing": "llm_polishing"}
    parts = []
    for path in _local("detectrl_x"):
        kind = path.split("binary_")[-1].replace("_open.json", "")
        d = pd.DataFrame(json.load(open(path)))
        d = d[d.lang == "english"].reset_index(drop=True)
        gid = [f"drlx:{kind}:{i}" for i in range(len(d))]
        if kind != "general":  # rewritten AI text only; the human side duplicates `general`
            d = d.assign(human_written_text=None)
        for lab, col in ((0, "human_written_text"), (1, "llm_generated_text")):
            sub = d[d[col].notna()]
            parts.append(pd.DataFrame({
                "doc_id": [f"{g}:{lab}" for g, ok in zip(gid, d[col].notna()) if ok],
                "source": "detectrl_x", "domain": "drlx:" + sub.domain.str.lower(),
                "academic": sub.domain == "Academic", "label": lab,
                "generator": "human" if lab == 0 else sub.model,
                "attack": attack_of[kind],
                "group_id": [g for g, ok in zip(gid, d[col].notna()) if ok],
                "bench_split": sub.split, "year": -1, "text": sub[col],
            }))
    return _finish(pd.concat(parts), "detectrl_x")


def pes2o(n_papers: int = 4000) -> pd.DataFrame:
    rows = []
    for path in _local("pes2o"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                meta = r.get("metadata") or {}
                created = str(r.get("created") or meta.get("created") or "")
                if not created or created[:10] >= PES2O_CUTOFF:
                    continue
                text = r["text"]
                if len(text.split()) < 1500:  # want full papers, not abstract-only records
                    continue
                fos = meta.get("s2fieldsofstudy") or meta.get("extfieldsofstudy") or ["unknown"]
                rows.append({"id": str(r["id"]), "created": created[:10], "text": text,
                             "licence": str(meta.get("oa_license", meta.get("license", ""))),
                             "field": str(fos[0]).lower().replace(" ", "_"),
                             "pdf_src": str(meta.get("pdf_src", ""))})
    d = pd.DataFrame(rows).drop_duplicates("id")
    print(f"[extract] pes2o candidates before sampling: {len(d)}", flush=True)
    print(d.field.value_counts().head(25).to_string(), flush=True)
    # stratify: at most n_papers/12 per field so small fields are represented
    d = d.sample(frac=1.0, random_state=SEED).groupby("field").head(n_papers // 12)
    d = d.sample(min(n_papers, len(d)), random_state=SEED)
    d.drop(columns="text").to_parquet(DOCS / "pes2o_meta.parquet", index=False)
    out = pd.DataFrame({
        "doc_id": "pes2o:" + d.id, "source": "pes2o", "domain": "pes2o:" + d.field,
        "academic": True, "label": 0, "generator": "human", "attack": "none",
        "group_id": "pes2o:" + d.id, "bench_split": "",
        "year": d.created.str[:4].astype(int), "text": d.text,
    })
    return _finish(out, "pes2o")


def theses_fr(n: int = 3000) -> pd.DataFrame:
    """English abstracts of PhD theses defended in France before 2022.

    Only the thesis id, defence date, discipline and abstracts are read; the dataset's
    personal columns (names, gender, birth dates, ...) are never loaded.
    """
    import pyarrow.parquet as pq

    (path,) = _local("theses_fr")
    k = range(8)
    cols = ["nnt", "defense_date", "discipline"] + [f"abstract.{i}" for i in k] + [
        f"abstract.{i}.language" for i in k]
    d = pq.read_table(path, columns=cols).to_pandas()
    en = pd.Series(None, index=d.index, dtype=object)
    for i in k:
        hit = en.isna() & d[f"abstract.{i}.language"].astype(str).str.lower().isin(["en", "eng"])
        en[hit] = d.loc[hit, f"abstract.{i}"]
    d = d.assign(abstract=en, year=pd.to_numeric(d.defense_date.astype(str).str[:4],
                                                 errors="coerce"))
    d = d[(d.year < 2022) & d.abstract.notna() & d.nnt.notna()]
    d = d[d.abstract.str.split().str.len().between(120, 1200)]
    d = d.drop_duplicates("abstract").drop_duplicates("nnt").sample(n, random_state=SEED)
    out = pd.DataFrame({
        "doc_id": "thesis:" + d.nnt.astype(str), "source": "theses_fr",
        "domain": "thesis_abstracts", "academic": True, "label": 0, "generator": "human",
        "attack": "none", "group_id": "thesis:" + d.nnt.astype(str), "bench_split": "",
        "year": d.year.astype(int), "text": d.abstract,
    })
    d[["nnt", "discipline", "year"]].to_parquet(DOCS / "theses_fr_meta.parquet", index=False)
    return _finish(out, "theses_fr")


def localgen() -> pd.DataFrame:
    """Long-form AI academic text generated by pipeline.generate (paired with peS2o papers)."""
    from .paths import RAW

    parts = [pd.read_parquet(p) for p in sorted(RAW.glob("localgen_*.parquet"))]
    d = pd.concat(parts, ignore_index=True)
    # strip markdown emphasis / heading markers the chat models add; keep the words
    text = strip_md(d.text)
    out = pd.DataFrame({
        "doc_id": "localgen:" + d.generator + ":" + d.paper_id,
        "source": "localgen", "domain": d.domain, "academic": True, "label": 1,
        "generator": d.generator, "attack": "none", "group_id": d.group_id,
        "bench_split": "", "year": 2026, "text": text,
    }).drop_duplicates("doc_id")
    return _finish(out, "localgen")


def informal() -> pd.DataFrame:
    """Informal-style AI text (notes, summaries, how-tos, e-mails) from generate_api --informal."""
    from .paths import RAW

    d = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("informal_*.parquet"))],
                  ignore_index=True)
    out = pd.DataFrame({
        "doc_id": "informal:" + d.paper_id, "source": "informal", "domain": d.domain,
        "academic": False, "label": 1, "generator": d.generator, "attack": "none",
        "group_id": d.group_id, "bench_split": "", "year": 2026, "text": strip_md(d.text),
    }).drop_duplicates("doc_id")
    return _finish(out, "informal")


STEPS = {"raid": raid, "mage": mage, "detectrl_x": detectrl_x, "pes2o": pes2o,
         "theses_fr": theses_fr, "localgen": localgen,
         "informal": informal}

if __name__ == "__main__":
    ensure_dirs()
    for name in sys.argv[1:] or list(STEPS):
        STEPS[name]()
