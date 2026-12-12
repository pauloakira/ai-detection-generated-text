"""Leave out every text of ours that a starting checkpoint may have been trained on.

    python -m pipeline.exclude list     # overlap tables on the SSD -> manifests/pretrain_overlap_excluded.csv
    python -m pipeline.exclude tables   # list -> reduced window table and fine-tune set on the SSD

The list holds hashes only (set, id): `id` is the benchmark text_sha1 for raid_slice, detectrl
and mage, and win_id for own_human. Source: pipeline.bench.pretrain_overlap (copies found in the
public training sets named for ShantanuT01/vanguard-ai-text-detector).

tables writes <DATASETS>/windows/windows_reduced.parquet (from windows_2026.12.4.parquet) and
<DATASETS>/finetune_reduced/ (from finetune/): the same rows minus the listed windows.
"""
from __future__ import annotations

import sys

import pandas as pd

from .paths import DATASETS, MANIFESTS, WINDOWS

LIST = MANIFESTS / "pretrain_overlap_excluded.csv"
WINDOWS_REDUCED = "windows_reduced.parquet"
FT_REDUCED = "finetune_reduced"


def excluded(*sets: str) -> set[str]:
    """Excluded ids of the given sets (all sets if none is given)."""
    d = pd.read_csv(LIST, dtype=str)
    return set(d.id[d.set.isin(sets)] if sets else d.id)


def write_list() -> None:
    from .bench.pretrain_overlap import report

    r = report()
    r = r[r.source != "control_raid"][["set", "id"]].drop_duplicates().sort_values(["set", "id"])
    r.to_csv(LIST, index=False)
    print(f"[exclude] {r.set.value_counts().to_dict()} -> {LIST}")


def write_tables() -> None:
    ids = excluded("own_human")
    w = pd.read_parquet(WINDOWS / "windows_2026.12.4.parquet")
    k = w[~w.win_id.isin(ids)]
    k.to_parquet(WINDOWS / WINDOWS_REDUCED, index=False)
    print(f"[exclude] windows {len(w)} -> {len(k)}")
    out = DATASETS / FT_REDUCED
    out.mkdir(exist_ok=True)
    for f in ("ft_data.parquet", "ft_roles.parquet"):
        d = pd.read_parquet(DATASETS / "finetune" / f)
        k = d[~d.win_id.isin(ids)]
        k.to_parquet(out / f, index=False)
        print(f"[exclude] {f}: {d.role.value_counts().to_dict()} -> "
              f"{k.role.value_counts().to_dict()}")


if __name__ == "__main__":
    {"list": write_list, "tables": write_tables}[sys.argv[1]]()
