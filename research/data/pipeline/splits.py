"""Document-level split assignment (never by window).

Every document gets exactly one `split`:
    train          fit the detectors' logistic maps, TF-IDF model and fusion
    calib          choose thresholds (human windows only) — never used for fitting
    test           in-distribution test (seen domains, seen generators, no attack)
    unseen_domain  academic fields / genres never seen in training
    unseen_gen     generators never seen in training
    adversarial    attacked text (homoglyph, zero-width, synonym, paraphrase, polishing, ...)

Assignment is a pure function of (source, group_id, domain, generator, attack), so all
documents sharing a human source (group_id) land in the same base split, and re-runs are
identical.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

# Academic fields (peS2o s2fieldsofstudy) held out of training and calibration.
UNSEEN_FIELDS = {"pes2o:history", "pes2o:philosophy", "pes2o:art", "pes2o:law"}
# Generators held out of training and calibration.
UNSEEN_GENERATORS = {
    "raid": {"gpt4", "cohere-chat"},
    "localgen": {"phi-3.5-mini-instruct", "grok-4.3"},
    "informal": {"grok-4.3"},
    "acad2": {"grok-4.3"},
}
FRACTIONS = (("train", 0.45), ("calib", 0.25), ("test", 0.30))


def _u(group_id: str) -> float:
    return int(hashlib.sha1(group_id.encode()).hexdigest()[:12], 16) / 16**12


def base_split(group_id: str) -> str:
    u, acc = _u(group_id), 0.0
    for name, frac in FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return FRACTIONS[-1][0]


def assign(docs: pd.DataFrame) -> pd.Series:
    """Return the split for each document (index-aligned)."""
    base = docs.group_id.map(base_split)
    split = base.copy()
    src, dom, gen, att = docs.source, docs.domain, docs.generator, docs.attack

    # --- benchmark-specific pools -------------------------------------------------------
    is_mage = src == "mage"
    mage_map = {"train": "train", "valid": "calib", "test": "test",
                "ood_gpt4": "unseen_gen", "ood_gpt4_para": "adversarial"}
    split[is_mage] = docs.bench_split[is_mage].map(mage_map)
    from .extract import MAGE_INFORMAL
    seen_genre = dom.isin([f"mage:{g}" for g in MAGE_INFORMAL])  # human + AI: in-domain test
    split[is_mage & ~docs.academic & ~seen_genre & (docs.bench_split == "test")] = "unseen_domain"

    # DetectRL-X: modern generators never used for fitting
    is_drlx = src == "detectrl_x"
    split[is_drlx] = np.where(docs.academic[is_drlx], "unseen_gen", "unseen_domain")
    drlx_att = is_drlx & (att != "none")
    # DetectRL-X applies its rewrites to its own test rows only; train rows are clean copies
    split[drlx_att] = np.where(docs.bench_split[drlx_att] == "test", "adversarial", "drop")

    # --- held-out domains and generators -------------------------------------------------
    split[dom.isin(UNSEEN_FIELDS)] = "unseen_domain"
    for s, gens in UNSEEN_GENERATORS.items():
        held = (src == s) & gen.isin(gens)
        # drop held-out AI text whose human source is in train; held-out fields are never
        # trained on, so their text is usable whatever its base split
        leak = (base[held] == "train") & ~dom[held].isin(UNSEEN_FIELDS)
        split[held] = np.where(leak, "drop", "unseen_gen")

    # --- attacks: only on test-split sources, so no attacked copy of a training text -----
    attacked = (src == "raid") & (att != "none")
    split[attacked] = np.where(base[attacked] == "test", "adversarial", "drop")
    return split
