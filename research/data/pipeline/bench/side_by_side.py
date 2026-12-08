"""Old vs new calibration on the benchmarks: one markdown table from two bench reports.

    python -m pipeline.bench.side_by_side reports/bench_<old>.json reports/bench_<new>.json \
        [--out reports/bench_compare_<old>_vs_<new>.md]

Both reports must come from pipeline.bench (same benchmark rows). Uses the `independent` view
(texts matching our train / calib windows excluded; each report used its own leak index).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# weak spots named in the 2026.12.2 run: (bench, grouping, value)
WEAK = [
    ("detectrl", "attack", "paraphrase_back_translation_llm"),
    ("detectrl", "attack", "paraphrase_polish_human"),
    ("detectrl", "attack", "paraphrase_dipper_human"),
    ("detectrl", "subset", "Paraphrase_Attacks_Human/paraphrase_attacks_human"),
    ("detectrl", "generator", "Claude-instant"),
    ("detectrl", "length_band", "0-100"),
    ("mage", "attack", "paraphrase_gpt35"),
    ("mage", "generator", "human_para"),
    ("mage", "length_band", "0-100"),
    ("mage", "domain", "hswag"),
    ("mage", "domain", "tldr"),
    ("raid_slice", "attack", "paraphrase"),
    ("raid_slice", "attack", "synonym"),
    ("raid_slice", "generator", "cohere"),
    ("raid_slice", "length_band", "0-100"),
    ("raid_slice", "domain", "abstracts"),
]


def _p(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def _a(x):
    return "–" if x is None else f"{x:.3f}"


def _pair(f, a, b):
    return f"{f(a)} → {f(b)}"


def _row(rows: list[dict], key: str, val: str) -> dict | None:
    return next((r for r in rows if r.get(key) == val), None)


def render(old: dict, new: dict) -> str:
    vo, vn = old["meta"]["calibration"], new["meta"]["calibration"]
    L = [f"# Benchmarks: calibration {vo} (fused GPT-2 + ModernBERT + TF-IDF) → {vn}\n",
         f"Old run `{old['meta']['run_id']}`, new run `{new['meta']['run_id']}`. Independent view. "
         "Each cell is old → new. `bench` = threshold tuned on the benchmark's own clean humans "
         "(oracle); `ours` = the calibration's published 1 % / 5 % operating points. Thresholds: "
         + ", ".join(f"{k}: {float(v):.4f} → {float(new['thresholds_ours'][k]):.4f}"
                     for k, v in old["thresholds_ours"].items()) + ".\n"]
    L.append("| benchmark | AUROC fused | TPR @ bench 1% / 5% | ours 1 %: TPR | ours 1 %: human FPR "
             "(attacked) | ours 5 %: TPR | ours 5 %: human FPR (attacked) |")
    L.append("|---|---|---|---|---|---|---|")
    for b in new["benches"]:
        so, sn = old["benches"][b]["independent"], new["benches"][b]["independent"]
        fo, fn = so["detectors"]["fused"], sn["detectors"]["fused"]
        oo, on = so["ours"], sn["ours"]
        k1, k5 = ("0.01", "0.05") if "0.01" in oo else (0.01, 0.05)
        L.append(
            f"| {b}{' (not independent)' if b == 'mage' else ''} | {_pair(_a, fo['auroc'], fn['auroc'])} | "
            f"{_p(fo['bench@0.01']['tpr'])} / {_p(fo['bench@0.05']['tpr'])} → "
            f"{_p(fn['bench@0.01']['tpr'])} / {_p(fn['bench@0.05']['tpr'])} | "
            f"{_pair(_p, oo[k1]['tpr'], on[k1]['tpr'])} | "
            f"{_pair(_p, oo[k1]['fpr_clean_humans'], on[k1]['fpr_clean_humans'])} "
            f"({_pair(_p, oo[k1]['fpr_attacked_humans'], on[k1]['fpr_attacked_humans'])}) | "
            f"{_pair(_p, oo[k5]['tpr'], on[k5]['tpr'])} | "
            f"{_pair(_p, oo[k5]['fpr_clean_humans'], on[k5]['fpr_clean_humans'])} "
            f"({_pair(_p, oo[k5]['fpr_attacked_humans'], on[k5]['fpr_attacked_humans'])}) |")
    L.append("\nModernBERT alone (old run's `p_modernbert` used the 2026.12.2 ModernBERT map; the "
             "ranking is the same in both): AUROC "
             + "; ".join(f"{b} {_a(old['benches'][b]['independent']['detectors']['p_modernbert']['auroc'])}"
                         f" → {_a(new['benches'][b]['independent']['detectors']['p_modernbert']['auroc'])}"
                         for b in new["benches"]) + ".\n")
    L.append("\n## Weak spots\n")
    L.append("| benchmark | group | n AI / human | AUROC fused | TPR ours 1 % / 5 % | "
             "human FPR ours 1 % / 5 % |")
    L.append("|---|---|---|---|---|---|")
    for b, key, val in WEAK:
        if b not in new["benches"]:
            continue
        ro = _row(old["benches"][b]["independent"]["by"][key], key, val)
        rn = _row(new["benches"][b]["independent"]["by"][key], key, val)
        if ro is None or rn is None:
            continue
        L.append(f"| {b} | {key} = {val} | {rn['n_ai']} / {rn['n_human']} | "
                 f"{_pair(_a, ro['auroc_fused'], rn['auroc_fused'])} | "
                 f"{_p(ro['tpr_ours@0.01'])} / {_p(ro['tpr_ours@0.05'])} → "
                 f"{_p(rn['tpr_ours@0.01'])} / {_p(rn['tpr_ours@0.05'])} | "
                 f"{_p(ro['fpr_ours@0.01'])} / {_p(ro['fpr_ours@0.05'])} → "
                 f"{_p(rn['fpr_ours@0.01'])} / {_p(rn['fpr_ours@0.05'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    old, new = json.loads(a.old.read_text()), json.loads(a.new.read_text())
    md = render(old, new)
    out = a.out or a.new.with_name(f"bench_compare_{old['meta']['calibration']}_vs_"
                                   f"{new['meta']['calibration']}.md")
    out.write_text(md)
    print(md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
