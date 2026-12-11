"""Recover the source genre of DetectRL's AI rows (their `data_type` names the attack, not the genre).

DetectRL's test files are written in blocks: the human rows of one genre (data_type = abstract,
document, story, content), then the AI rows made from them. An AI row's genre is therefore the
genre of the last human block above it ("block" rule). The human-attack files
(Paraphrase_Attacks_Human, Perturbation_Attacks_Human) label no row with its genre but keep the
same layout: eight alternating blocks in the genre order abstract, document, story, content
("order" rule; spot-checked by reading the first rows of each block). The Varying_Length files are shuffled,
so there an AI row gets the genre of a row elsewhere in DetectRL whose text starts with the same
words ("prefix" rule: first 8 normalised words, only when every match agrees). Rows neither rule
settles stay "" (unknown) and are left out of genre breakdowns.

    python -m pipeline.bench.detectrl_domain      # prints coverage per file group
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from . import data

PREFIX_WORDS = 8
ORDER = ["arxiv", "xsum", "writing_prompt", "yelp_review"]   # abstract, document, story, content


def _prefix(text: str) -> str:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(w[:PREFIX_WORDS]) if len(w) >= PREFIX_WORDS else ""


def domains(cache: Path) -> pd.DataFrame:
    """One row per DetectRL test row: text_id (as in pipeline.bench.data), domain, rule."""
    rows, by_prefix = [], defaultdict(set)
    files = {p: json.loads(data._github(p, cache).read_text()) for p in data.DETECTRL_FILES}
    for path, recs in files.items():
        stem = path.split("/")[-1].removesuffix("_test.json")
        fixed = data.DETECTRL_FILE_DOMAIN.get(stem, "")
        shuffled = path.startswith("Varying_Length/")
        cur = ""
        labelled = any(str(r.get("data_type", "")) in data.DETECTRL_DOMAIN for r in recs)
        run_ix, prev, run_of = -1, None, []
        for r in recs:
            k = (str(r.get("label", "")), str(r.get("data_type", "")))
            run_ix += k != prev
            prev = k
            run_of.append(run_ix)
        by_order = not labelled and not fixed and not shuffled and run_ix + 1 == 2 * len(ORDER)
        for i, r in enumerate(recs):
            dt = str(r.get("data_type", ""))
            human = str(r.get("label", "")).lower() == "human"
            if dt in data.DETECTRL_DOMAIN:
                dom, rule = data.DETECTRL_DOMAIN[dt], "label"
                cur = dom
            elif fixed:
                dom, rule = fixed, "file"
            elif by_order:
                dom, rule = ORDER[run_of[i] // 2], "order"
            elif not shuffled and cur and not human:
                dom, rule = cur, "block"
            else:
                dom, rule = "", ""
            tid = f"{path.split('/')[0]}/{stem}:{i}"
            rows.append({"text_id": tid, "domain": dom, "rule": rule,
                         "prefix": _prefix(str(r.get("text", "")))})
            if dom and rows[-1]["prefix"]:
                by_prefix[rows[-1]["prefix"]].add(dom)
    d = pd.DataFrame(rows)
    todo = d.domain.eq("") & d.prefix.ne("")
    hit = d.loc[todo, "prefix"].map(lambda p: next(iter(by_prefix[p]))
                                    if len(by_prefix.get(p, ())) == 1 else "")
    d.loc[todo, "domain"] = hit
    d.loc[todo & hit.ne("").reindex(d.index, fill_value=False), "rule"] = "prefix"
    return d[["text_id", "domain", "rule"]]


def main() -> None:
    from ..paths import SSD

    d = domains(SSD / "bench_cache")
    d["group"] = d.text_id.str.split("/").str[0]
    print(pd.crosstab(d.group, d.rule.replace("", "unknown")))
    print(d.domain.replace("", "unknown").value_counts().to_dict())


if __name__ == "__main__":
    main()
