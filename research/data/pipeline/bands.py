"""Length-band operating points and the fine-tune success criteria, for one or more versions.

    python -m pipeline.bands 2026.12.0 2026.12.1   # -> reports/bands_<last>.{json,md}

For each band of window length (words) it reports two things:
  global   the version's own fused thresholds (what the app applies today)
  per-band thresholds chosen on split=calib human windows of that band only, at 1% and 5% FPR,
           taking the stricter of the academic and informal thresholds and never looser than
           the global threshold (as train.py does); measured on split=test humans (FPR),
           held-out grok-4.3 (TPR), and DetectRL-X academic gemini-2.5-flash / gpt-4o (TPR)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from .paths import CALIBRATION, REPORTS
from .train import threshold_at_fpr

from .train import LENGTH_BANDS as BANDS  # noqa: E402
FPRS = (0.01, 0.05)


def analyse(version: str) -> dict:
    sc = pd.read_parquet(CALIBRATION / version / "scores.parquet")
    cal = json.loads((CALIBRATION / version / "calibration.json").read_text())
    gthr = {round(o["target_fpr"], 2): o["threshold"] for o in cal["operating_points"]}
    clean = sc.attack == "none"
    target = sc.register.isin(["academic", "informal"]) & clean
    cal_h = sc[(sc.split == "calib") & (sc.label == 0) & target]
    test_h = sc[(sc.split == "test") & (sc.label == 0) & target]
    test_h_ac = test_h[test_h.register == "academic"]
    test_h_inf = test_h[test_h.register == "informal"]
    grok = sc[(sc.generator == "grok-4.3") & (sc.split == "unseen_gen")]
    drlx = sc[(sc.source == "detectrl_x") & (sc.split == "unseen_gen") & clean &
              sc.generator.isin(["gemini-2.5-flash", "gpt-4o"])]
    # unseen-domain humans still in evaluation (with --ood-calib, half moved to calib_ood)
    ood_h = sc[(sc.split == "unseen_domain") & (sc.label == 0) & clean]
    sets = {"ood_human": ood_h,
            "ood_human_webtext": ood_h[ood_h.domain == "drlx:webtext"],
            "ood_human_seo": ood_h[ood_h.domain == "drlx:seo"],
            "test_human": test_h, "test_human_academic": test_h_ac,
            "test_human_informal": test_h_inf, "test_ai": sc[(sc.split == "test") &
                                                            (sc.label == 1) & target],
            "grok": grok, "drlx_gemini_gpt4o": drlx}
    out = {"version": version, "global_thresholds": gthr, "bands": []}

    def rate(d, t):
        return None if len(d) == 0 else float((d.fused.values >= t).mean())

    for lo, hi in BANDS:
        inb = lambda d: d[(d.n_words >= lo) & (d.n_words <= hi)]  # noqa: E731
        rec = {"band": f"{lo}-{hi}", "n": {k: int(len(inb(v))) for k, v in sets.items()},
               "n_calib_human": int(len(inb(cal_h)))}
        for f in FPRS:
            # same rule as train.py: the stricter of the per-register thresholds in this band
            if cal.get("operating_points_by_length"):   # the version's own band thresholds
                bt = next(o["threshold"] for b in cal["operating_points_by_length"]["bands"]
                          if b["min_words"] == lo for o in b["operating_points"]
                          if round(o["target_fpr"], 2) == f)
            else:
                bt = max(gthr[f], max(threshold_at_fpr(g.fused.values, f)
                                      for _, g in inb(cal_h).groupby("register")))
            for kind, t in (("global", gthr[f]), ("band", bt)):
                if t is None:
                    continue
                rec[f"{kind}@{f}"] = {"threshold": t, **{k: rate(inb(v), t)
                                                          for k, v in sets.items()}}
        out["bands"].append(rec)
    # whole-length DetectRL-X at the global 5% threshold (success criterion)
    out["drlx_tpr@0.05_global"] = rate(drlx, gthr[0.05])
    out["grok_tpr_global"] = {f: rate(grok, gthr[f]) for f in FPRS}
    out["ood_human_fpr_global"] = {k: {f: rate(sets[k], gthr[f]) for f in FPRS}
                                   for k in ("ood_human", "ood_human_webtext", "ood_human_seo")}
    out["n_ood_human"] = int(len(ood_h))
    return out


def _p(x):
    return "–" if x is None else f"{100 * x:.1f}%"


def main(versions: list[str]) -> None:
    res = [analyse(v) for v in versions]
    L = ["# Length-band operating points\n", "Windows are banded by length in words. "
         "`global` = the version's own fused thresholds; `band` = max(global, threshold re-chosen on "
         "calib human windows of that band).\n"]
    for r in res:
        L.append(f"\n## {r['version']}\n")
        L.append(f"DetectRL-X academic Gemini-2.5-Flash + GPT-4o TPR at global 5%: "
                 f"{_p(r['drlx_tpr@0.05_global'])}; held-out Grok TPR at global 1% / 5%: "
                 f"{_p(r['grok_tpr_global'][0.01])} / {_p(r['grok_tpr_global'][0.05])}\n")
        o = r["ood_human_fpr_global"]
        L.append(f"Held-out unseen-domain human FPR at global 1% / 5% (n = {r['n_ood_human']}): "
                 f"all {_p(o['ood_human'][0.01])} / {_p(o['ood_human'][0.05])}, webtext "
                 f"{_p(o['ood_human_webtext'][0.01])} / {_p(o['ood_human_webtext'][0.05])}, SEO "
                 f"{_p(o['ood_human_seo'][0.01])} / {_p(o['ood_human_seo'][0.05])}\n")
        L.append("| band | op | thr | human FPR (acad / inf) | unseen-domain human FPR | "
                 "test AI TPR | Grok TPR | DRLX TPR | n human / Grok |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for b in r["bands"]:
            for f in FPRS:
                for kind in ("global", "band"):
                    m = b.get(f"{kind}@{f}")
                    if not m:
                        continue
                    L.append(f"| {b['band']} | {kind} {int(f * 100)}% | {m['threshold']:.3f} | "
                             f"{_p(m['test_human'])} ({_p(m['test_human_academic'])} / "
                             f"{_p(m['test_human_informal'])}) | {_p(m['ood_human'])} | "
                             f"{_p(m['test_ai'])} | "
                             f"{_p(m['grok'])} | {_p(m['drlx_gemini_gpt4o'])} | "
                             f"{b['n']['test_human']} / {b['n']['grok']} |")
    name = versions[-1]
    (REPORTS / f"bands_{name}.json").write_text(json.dumps(res, indent=1))
    (REPORTS / f"bands_{name}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
