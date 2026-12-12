"""Split the academic benchmark subsets into a part for choosing between variants and a part for
the final numbers (docs section 13).

    python -m pipeline.bench.holdout      # -> <SSD>/bench/robust_split.parquet + a digest in manifests/

Every text goes to "choose" or "final" together with everything made from the same source: RAID by
source_id; DetectRL names no source, so its arXiv texts are linked when their TF-IDF cosine is at
least LINK (an original and its paraphrase, polish, perturbation or shorter cut). MAGE takes no
part in choosing, so all of it is "final".

Groups holding LLM-polished human text are sorted by the live model's highest score on those texts
and split pair by pair, so both parts are equally hard for the live model; all other groups go by
a hash. Only the live model's saved scores are read. Excluded texts (pipeline.exclude) are left out.
Nothing but hashes and counts is written.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..exclude import excluded
from ..paths import MANIFESTS, SSD
from . import academic as A
from . import data

OUT = SSD / "bench" / "robust_split.parquet"
DIGEST = MANIFESTS / "robust_split.json"
LIVE_RUN = "offline-2026.12.3"     # the live weights; only the order of scores is used
LINK = 0.40
SALT = "step4"


def _u(key: str) -> float:
    return int(hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def link_groups(texts: list[str], cut: float = LINK) -> np.ndarray:
    """Connected components of texts whose TF-IDF cosine is >= cut."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer

    x = TfidfVectorizer(min_df=2, max_df=0.2, sublinear_tf=True,
                        token_pattern=r"[a-zA-Z]{4,}").fit_transform(texts)
    rows, cols = [], []
    for i in range(0, x.shape[0], 500):
        s = (x[i:i + 500] @ x.T).tocoo()
        k = s.data >= cut
        rows.append(s.row[k] + i)
        cols.append(s.col[k])
    r, c = np.concatenate(rows), np.concatenate(cols)
    n = len(texts)
    return connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)),
                                directed=False)[1]


def assign(groups: pd.Series, polished_score: pd.Series) -> dict:
    """group -> part. polished_score: live score per row, NaN where the row is not polished human."""
    top = polished_score.groupby(groups.values).max().dropna()
    order = sorted(top.index, key=lambda g: (-top[g], str(g)))
    part = {}
    for i in range(0, len(order), 2):
        pair = order[i:i + 2]
        first = _u(str(pair[0])) < 0.5
        for j, g in enumerate(pair):
            part[g] = "choose" if (j == 0) == first else "final"
    for g in set(groups) - set(part):
        part[g] = "choose" if _u(str(g)) < 0.5 else "final"
    return part


def raid_sources(cache, ids: set[str]) -> pd.Series:
    import pyarrow.parquet as pq

    s, out = data.SOURCES["raid_parquet"], []
    for fn in s["files"][:10]:
        t = pq.read_table(data._hf(s["repo_id"], fn, s["revision"], cache),
                          columns=["id", "source_id"]).to_pandas()
        out.append(t[t.id.isin(ids)])
    return pd.concat(out).drop_duplicates("id").set_index("id").source_id


def main() -> None:
    cache = SSD / "bench_cache"
    drop = excluded("raid_slice", "detectrl", "mage")
    B = {k: d[~d.text_sha1.isin(drop) & d.domain.isin(A.ACADEMIC[k])]
         for k, d in A.load_bench(LIVE_RUN).items()}
    res = []
    r = B["raid_slice"].copy()
    src = raid_sources(cache, set(r.text_id))
    r["group"] = "raid:" + r.text_id.map(src)
    assert r.group.notna().all()
    d = B["detectrl"].copy()
    tx = data.detectrl(cache).set_index("text_id").text
    u = d.drop_duplicates("text_sha1")[["text_id", "text_sha1"]]
    g = link_groups(u.text_id.map(tx).tolist())
    # a component is named by its smallest text hash, so the split does not depend on row order
    name = pd.Series(u.text_sha1.values).groupby(g).min()
    d["group"] = "detectrl:" + d.text_sha1.map(dict(zip(u.text_sha1, name[g].values)))
    for b, x in (("raid_slice", r), ("detectrl", d)):
        # a hash shared by two groups would straddle the parts: keep the first group's
        x["group"] = x.groupby("text_sha1").group.transform("min")
        pol = x.fused.where((x.label == 0) & (x.attack == "paraphrase_polish_human"))
        x["part"] = x.group.map(assign(x.group, pol))
        res.append(x.assign(bench=b))
    res.append(B["mage"].assign(bench="mage", group="", part="final"))
    x = pd.concat(res)
    out = x[["bench", "text_sha1", "group", "part"]].drop_duplicates(["bench", "text_sha1"])
    out = out.sort_values(["bench", "text_sha1"]).reset_index(drop=True)
    out.to_parquet(OUT, index=False)
    big = out[out.bench == "detectrl"].group.value_counts()
    print(f"[holdout] DetectRL: {len(big)} groups, largest {big.head(5).tolist()} texts")
    kind = np.where(x.label == 1, "ai", np.where(x.attack == "none", "human", np.where(
        x.attack == "paraphrase_polish_human", "human_polished", "human_attacked")))
    t = x.groupby([x.bench, x.part, kind]).text_sha1.agg(["size", "nunique"])
    print(t)
    dg = hashlib.sha256("\n".join(out.bench + out.text_sha1 + out.part).encode()).hexdigest()
    DIGEST.write_text(json.dumps({"sha256": dg, "link": LINK, "salt": SALT, "rows": {
        " ".join(k): {"rows": int(v["size"]), "unique": int(v["nunique"])}
        for k, v in t.iterrows()}}, indent=1) + "\n")
    print(f"[holdout] -> {OUT} ({dg[:12]})")


if __name__ == "__main__":
    main()
