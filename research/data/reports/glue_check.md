# Glued sentences: repaired and scored again (docs section 15.3)

Repair: one space where a sentence runs into the next ('species.Another'). Choosing halves only. % at each model's 1 % point.

## Verdict

- **A: learned "glued = human": yes; matters for false alarms: no** (glued human windows flagged 0.0 → 0.0 %; threshold-setting humans after repair 0.1 %)
- **P14: learned "glued = human": yes; matters for false alarms: no** (glued human windows flagged 0.0 → 0.0 %; threshold-setting humans after repair 0.1 %)
- **PA65: learned "glued = human": yes; matters for false alarms: no** (glued human windows flagged 0.0 → 0.0 %; threshold-setting humans after repair 0.1 %)

## The same windows before and after (old score map and thresholds)

| model | windows | n | mean logit change | 95 % interval | share moved | flagged before % | flagged after % |
|---|---|---|---|---|---|---|---|
| A | human, glue repaired | 1681 | +0.257 | +0.229 to +0.285 | 81.2 | 0.0 | 0.0 |
| A | AI, glue repaired | 20 | +0.248 | +0.113 to +0.403 | 75.0 | 85.0 | 85.0 |
| A | human, glue added (placebo) | 1000 | -0.348 | -0.396 to -0.307 | 85.6 | 0.1 | 0.0 |
| P14 | human, glue repaired | 1681 | +0.630 | +0.594 to +0.668 | 96.2 | 0.0 | 0.0 |
| P14 | AI, glue repaired | 20 | +0.537 | +0.160 to +1.043 | 70.0 | 75.0 | 85.0 |
| P14 | human, glue added (placebo) | 1000 | -0.574 | -0.617 to -0.533 | 92.0 | 0.0 | 0.0 |
| PA65 | human, glue repaired | 1681 | +0.433 | +0.405 to +0.463 | 95.6 | 0.0 | 0.0 |
| PA65 | AI, glue repaired | 20 | +0.418 | +0.109 to +0.803 | 70.0 | 75.0 | 90.0 |
| PA65 | human, glue added (placebo) | 1000 | -0.442 | -0.486 to -0.400 | 93.8 | 0.0 | 0.0 |

By source, human, glue repaired (mean logit change): A mage +0.502 (n 7), pes2o +0.243 (n 1450), raid +1.202 (n 8), theses_fr +0.306 (n 216); P14 mage +0.492 (n 7), pes2o +0.614 (n 1450), raid +1.242 (n 8), theses_fr +0.719 (n 216); PA65 mage +0.488 (n 7), pes2o +0.420 (n 1450), raid +1.293 (n 8), theses_fr +0.492 (n 216)

## Every set, before and after (thresholds refit on the repaired calibration text)

| | A before | A after | P14 before | P14 after | PA65 before | PA65 after |
|---|---|---|---|---|---|---|
| thresholds: 1 % point | 0.9859 | 0.9859 | 0.9887 | 0.9887 | 0.9889 | 0.9889 |
| thresholds: 5 % point | 0.9714 | 0.9713 | 0.9060 | 0.9045 | 0.9567 | 0.9564 |
| threshold-setting humans flagged | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| choosing: human abstracts flagged | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| choosing: polished human flagged | 6.7 | 7.8 | 1.8 | 1.8 | 2.5 | 2.6 |
| choosing: unedited AI caught | 82.3 | 83.1 | 77.7 | 78.1 | 80.0 | 80.4 |
| choosing: polished AI caught | 72.9 | 75.9 | 62.9 | 64.7 | 66.7 | 69.2 |
| choosing: edited AI caught (mean of six) | 46.4 | 46.9 | 57.8 | 58.1 | 55.0 | 55.4 |
| RAID abstracts: AI caught | 85.0 | 85.0 | 85.1 | 85.1 | 85.6 | 85.7 |
| RAID abstracts: humans flagged, 1 % / 5 % point | 0.4 / 3.6 | 0.4 / 3.6 | 0.9 / 6.7 | 0.9 / 6.7 | 0.4 / 4.5 | 0.4 / 4.5 |
| RAID abstracts: AUROC | 0.9847 | 0.9847 | 0.9830 | 0.9830 | 0.9841 | 0.9841 |
| DetectRL arXiv: AI caught | 58.9 | 59.4 | 63.8 | 64.2 | 62.7 | 63.4 |
| DetectRL arXiv: humans flagged, 1 % / 5 % point | 0.0 / 0.4 | 0.0 / 0.5 | 0.1 / 2.2 | 0.1 / 2.4 | 0.0 / 0.9 | 0.1 / 1.0 |
| DetectRL arXiv: polished humans flagged | 5.6 | 6.2 | 1.9 | 2.5 | 2.5 | 3.1 |
| DetectRL arXiv: AUROC | 0.9475 | 0.9465 | 0.9568 | 0.9563 | 0.9550 | 0.9542 |

## Human score distributions (fused score; 10th, 50th, 90th, 99th percentile)

| model | set | before | after |
|---|---|---|---|
| A | choosing | 0.012 / 0.014 / 0.033 / 0.756 | 0.012 / 0.014 / 0.035 / 0.753 |
| A | choosing polished | 0.014 / 0.326 / 0.985 / 0.987 | 0.014 / 0.466 / 0.985 / 0.988 |
| A | raid_slice | 0.012 / 0.015 / 0.648 / 0.983 | 0.012 / 0.015 / 0.642 / 0.983 |
| A | detectrl | 0.012 / 0.013 / 0.052 / 0.914 | 0.012 / 0.014 / 0.053 / 0.936 |
| P14 | choosing | 0.014 / 0.017 / 0.068 / 0.909 | 0.014 / 0.018 / 0.067 / 0.931 |
| P14 | choosing polished | 0.015 / 0.031 / 0.956 / 0.989 | 0.015 / 0.034 / 0.964 / 0.990 |
| P14 | raid_slice | 0.013 / 0.017 / 0.785 / 0.988 | 0.014 / 0.017 / 0.781 / 0.988 |
| P14 | detectrl | 0.013 / 0.017 / 0.124 / 0.972 | 0.014 / 0.018 / 0.134 / 0.974 |
| PA65 | choosing | 0.014 / 0.016 / 0.036 / 0.839 | 0.014 / 0.016 / 0.039 / 0.860 |
| PA65 | choosing polished | 0.015 / 0.042 / 0.977 / 0.990 | 0.015 / 0.051 / 0.980 / 0.990 |
| PA65 | raid_slice | 0.014 / 0.016 / 0.625 / 0.988 | 0.014 / 0.016 / 0.619 / 0.988 |
| PA65 | detectrl | 0.014 / 0.016 / 0.069 / 0.955 | 0.014 / 0.016 / 0.074 / 0.963 |

Threshold-setting human windows (live model's calibration set): 6749, of which 18.1 % contain glue.
