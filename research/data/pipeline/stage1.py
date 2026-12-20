"""Why did 2026.12.5 flag more polished human text? (docs section 14.7)

    python -m pipeline.stage1 data                    # finetune2 without the LLM rewrites
    python -m pipeline.stage1 report --out reports/stage1_rewrites

DetectRL's arxiv_2800.json holds 2,800 abstracts with every edited version. Sources are split by a
hash of their id: 1,000 for choosing ("dev"), the rest ("final") for one later scoring. Texts in
the test files we scored before are removed by hash. The file is read on Modal only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd

MASTER = ("https://raw.githubusercontent.com/NLP2CT/DetectRL/"
          "3472f0ae3cc81133c821e901f6d5c8f79c60dd23/Benchmark/Original_Dataset/arxiv_2800.json")
N_SOURCES, N_DEV = 2800, 1000
CONTROL, DROPPED = ["B", "ctrl_s14"], ["norw_s13", "norw_s14"]   # paired by seed (13, 14)
HUMAN = "paraphrase_polish_human"
CONFIRM, REFUTE = 0.04, 0.02
EDITED = ["paraphrase_polish_llm", "paraphrase_dipper_llm", "paraphrase_back_translation_llm",
          "adversarial_character_llm", "adversarial_word_llm", "adversarial_character_word_llm"]


def _dev_ids() -> set[int]:
    h = lambda i: hashlib.sha1(f"stage1:{i}".encode()).hexdigest()  # noqa: E731
    return set(sorted(range(1, N_SOURCES + 1), key=h)[:N_DEV])


DEV = _dev_ids()


def part_of(i: int) -> str:
    return "dev" if int(i) in DEV else "final"


def fetch_master() -> list[dict]:
    import urllib.request

    with urllib.request.urlopen(MASTER, timeout=120) as r:
        return json.load(r)


def texts_of(master: list[dict], seen: set[str]) -> pd.DataFrame:
    """id, llm, kind, text of every version, cleaned as DetectRL writes its files, minus `seen`."""
    rows = []
    for r in master:
        for k, v in r.items():
            if not isinstance(v, str) or not (k in ("abstract", "direct_prompt") or
                                              k.startswith(("prompt_", "paraphrase_",
                                                            "adversarial_", "perturbation_"))):
                continue
            t = re.sub(r"\n", "", v.strip())
            if t and hashlib.sha1(t.encode()).hexdigest()[:16] not in seen:
                rows.append((int(r["id"]), r["llm_type"], k, t))
    return pd.DataFrame(rows, columns=["id", "llm", "kind", "text"])


def drop_rewrites(ft: pd.DataFrame) -> pd.DataFrame:
    return ft[~ft.win_id.str.startswith("acad2:rewrite:")].reset_index(drop=True)


def data() -> None:
    from .paths import DATASETS

    ft = pd.read_parquet(DATASETS / "finetune2" / "ft_data.parquet")
    out = drop_rewrites(ft)
    d = DATASETS / "finetune2_norewrite"
    d.mkdir(exist_ok=True)
    out.to_parquet(d / "ft_data.parquet", index=False)
    print(f"[stage1] {len(ft)} -> {len(out)} windows; dropped by role "
          f"{ft[~ft.win_id.isin(out.win_id)].role.value_counts().to_dict()}")


def verdict(control: list[float], dropped: list[float], live: float) -> dict:
    """Flag rates of polished human text at each model's own 1 % point (docs section 14.7)."""
    drops = [c - d for c, d in zip(control, dropped)]
    m, harm = float(np.mean(drops)), float(np.mean(control)) - live
    v = ("uninformative" if harm < CONFIRM else
         "confirmed" if m >= CONFIRM and min(drops) > 0 else
         "refuted" if m < REFUTE else "inconclusive")
    return {"verdict": v, "mean_drop": m, "drops": drops, "control_minus_live": harm,
            "explained": m / harm if harm > 0 else None}


def report(out: str) -> None:
    from .bench.metrics import auroc
    from .robust import SCORES, cal_table, calibrate

    cal, S, T = cal_table(), {}, {}
    for n in ["A", *CONTROL, *DROPPED]:
        c = calibrate(cal, pd.read_parquet(SCORES / n / "cal.parquet").set_index("key").logit)
        x = pd.read_parquet(SCORES / n / "dev.parquet")
        S[n] = pd.Series(c["fused"](x.logit.values)).groupby(
            x.key.str.rsplit("|", n=1).str[0].values).mean()
        T[n] = c["thresholds"]
    ix = S["A"].index
    meta = pd.Series(ix).str.split("|", expand=True).set_axis(["kind", "id", "llm"], axis=1)
    R = {}
    for n, s in S.items():
        s = s.reindex(ix).values
        assert not np.isnan(s).any()
        f1, f5 = s >= T[n][0.01], s >= T[n][0.05]
        pol, raw = (meta.kind == HUMAN).values, (meta.kind == "direct_prompt").values
        eq = np.quantile(s[raw], 0.2)     # catches 80 % of unedited AI text
        R[n] = {"thresholds": {str(k): v for k, v in T[n].items()}, "polished@1": f1[pol].mean(), "polished@5": f5[pol].mean(),
                "polished_at_80_recall": (s[pol] >= eq).mean(),
                "auroc_ai_vs_polished": auroc(np.r_[np.zeros(pol.sum()), np.ones(raw.sum())],
                                              np.r_[s[pol], s[raw]]),
                "edited_ai@1": float(np.mean([f1[(meta.kind == k).values].mean() for k in EDITED
                                              if (meta.kind == k).any()])),
                "kinds@1": pd.Series(f1).groupby(meta.kind.values).mean().to_dict(),
                "polished@1_by_llm": pd.Series(f1[pol]).groupby(meta.llm.values[pol]).mean().to_dict()}
    P = lambda k: [float(R[n][k]) for n in CONTROL], lambda k: [float(R[n][k]) for n in DROPPED]
    v = verdict(P[0]("polished@1"), P[1]("polished@1"), float(R["A"]["polished@1"]))
    v["drop_at_80_recall"] = float(np.mean(P[0]("polished_at_80_recall")) -
                                   np.mean(P[1]("polished_at_80_recall")))
    if v["verdict"] == "confirmed" and v["drop_at_80_recall"] <= 0:
        v["verdict"] = "inconclusive"     # only the threshold moved
    n = meta.kind.value_counts().to_dict()
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    names = list(R)
    L = ["# Stage 1: does dropping the rewrites undo 2026.12.5's harm?", "",
         f"Rule: docs section 14.7. Verdict: **{v['verdict']}**. % flagged as AI at each model's "
         "own 1 % point unless stated.", "", "| | n | " + " | ".join(names) + " |",
         "|" + "---|" * (len(names) + 2)]
    for k, lab in [("polished@1", "polished human"), ("polished@5", "polished human, 5 % point"),
                   ("polished_at_80_recall", "polished human, where 80 % of unedited AI is caught"),
                   ("edited_ai@1", "edited AI, mean of kinds")]:
        L.append(f"| {lab} | {n[HUMAN] if 'polished' in k else ''} | "
                 + " | ".join(pc(R[m][k]) for m in names) + " |")
    L += [f"| {k} | {n[k]} | " + " | ".join(pc(R[m]["kinds@1"][k]) for m in names) + " |"
          for k in sorted(n)]
    L += [f"| polished human by {g} | | " + " | ".join(pc(R[m]["polished@1_by_llm"][g])
                                                       for m in names) + " |"
          for g in sorted(R["A"]["polished@1_by_llm"])]
    L += ["", "AUROC, unedited AI against polished human: "
          + ", ".join(f"{m} {R[m]['auroc_ai_vs_polished']:.3f}" for m in names), "", "```",
          json.dumps(v, indent=1), "```", ""]
    print("\n".join(L))
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L))
    with open(f"{out}.json", "w") as f:
        json.dump({"verdict": v, "n": n, "models": R}, f, indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    data() if a.cmd == "data" else report(a.out)
