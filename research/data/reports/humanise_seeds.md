# Humanised AI text: three fresh seeds of the stage 1 recipe

Rule: docs sections 17.23.2 and 17.24, fixed before any training or scoring. The verdict reads H16, H17 and H18 only (mean3 = their mean); H14, H15 and the five-seed mean (mean5) are reported outside the rule. A is the live model (2026.12.4) as deployed. % flagged as AI at each model's own 1 % point unless stated. Check 4's RAID human rates read stage 1's 224 clean RAID humans (docs 17.24), so one text still moves a rate by 0.45 points; counts are shown next to them. The widened set (2214 texts from 225 sources, clean plus attacked) is reported outside the rule. No final-test text and no test set B was scored.

**Mean of three passes all seven checks:** no. **Every seed within the worst-seed limit:** no. **Seed that would ship:** none passes alone. **Ships: nothing, 2026.12.4 stays.**

| | A | H16 | H17 | H18 | mean3 | H14 | H15 | mean5 | V2 |
|---|---|---|---|---|---|---|---|---|---|
| **polished human** (n 871) | 6.7 | 3.7 | 3.1 | 1.4 | 2.7 | 1.8 | 2.3 | 2.5 | 1.5 |
| **edited AI, mean of six kinds** | 46.4 | 68.5 | 74.1 | 60.7 | 67.8 | 62.1 | 68.9 | 66.9 | 67.0 |
| change against live, 95 % interval | +0.0 to +0.0 | +20.6 to +23.7 | +26.3 to +29.3 | +12.8 to +16.0 | +19.9 to +22.9 | +14.2 to +17.4 | +21.1 to +24.1 | +19.0 to +21.9 | +19.2 to +22.1 |
| **unedited AI** | 82.3 | 84.8 | 84.5 | 80.0 | 83.1 | 82.7 | 82.5 | 82.9 | 81.1 |
| **polished AI** | 72.9 | 72.3 | 71.4 | 63.4 | 69.0 | 65.3 | 71.1 | 68.7 | 67.8 |
| RAID abstracts (choose half), AUROC | 0.9847 | 0.9826 | 0.9837 | 0.9832 | 0.9831 | 0.9841 | 0.9835 | 0.9834 | 0.9852 |
| RAID AI caught | 85.0 | 87.4 | 89.3 | 86.5 | 87.7 | 87.4 | 87.2 | 87.6 | 85.6 |
| RAID human, 1 % point (texts of 224 clean) | 0.4 (1/224) | 0.9 (2/224) | 2.2 (5/224) | 0.4 (1/224) | 1.2 (2.67/224) | 0.4 (1/224) | 0.9 (2/224) | 1.0 (2.2/224) | 0.4 (1/224) |
| RAID human, 5 % point (texts of 224 clean) | 3.6 (8/224) | 6.7 (15/224) | 8.0 (18/224) | 6.7 (15/224) | 7.1 (16/224) | 5.4 (12/224) | 4.9 (11/224) | 6.3 (14.2/224) | 6.7 (15/224) |
| **humanised AI** (n 120) | 38.3 | 79.2 | 79.2 | 61.7 | 73.3 | 71.7 | 77.5 | 73.8 | 63.3 |
| change against live, 95 % interval | +0.0 to +0.0 | +30.8 to +50.0 | +31.7 to +50.0 | +13.3 to +33.3 | +26.1 to +43.6 | +23.3 to +43.3 | +29.2 to +49.2 | +26.5 to +44.2 | +14.2 to +35.8 |
| **humanised human** (n 76) | 3.9 | 2.6 | 1.3 | 0.0 | 1.3 | 1.3 | 0.0 | 1.1 | 1.3 |
| polished human at the 1 % point ≤ 5.0 % | **no** | yes | yes | yes | yes | yes | yes | yes | yes |
| edited AI ≥ live + 5 points, 95 % interval above 0 | **no** | yes | yes | yes | yes | yes | yes | yes | yes |
| unedited AI ≥ live − 3 points | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| RAID AUROC ≥ live − 0.005 | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| RAID AI caught ≥ live − 3 points | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| RAID human, 1 % point ≤ 1 % or live's rate | yes | yes | **no** | yes | **no** | yes | yes | yes | yes |
| RAID human, 5 % point ≤ 5 % or live's rate | yes | **no** | **no** | **no** | **no** | **no** | yes | **no** | **no** |
| polished AI ≥ live − 3 points | yes | yes | yes | **no** | **no** | **no** | yes | **no** | **no** |
| humanised AI ≥ live + 10 points, 95 % interval above 0 | **no** | yes | yes | yes | yes | yes | yes | yes | yes |
| humanised human at the 1 % point ≤ 5.0 % | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| **all seven checks** | no | no | no | no | no | no | yes | no | no |

## Worst-seed limit (rule part 2)

| | A | H16 | H17 | H18 | H14 | H15 |
|---|---|---|---|---|---|---|
| polished human ≤ 7.0 % | yes | yes | yes | yes | yes | yes |
| edited AI ≥ live + 3 | **no** | yes | yes | yes | yes | yes |
| unedited AI ≥ live − 5 | yes | yes | yes | yes | yes | yes |
| RAID AUROC ≥ live − 0.008 | yes | yes | yes | yes | yes | yes |
| RAID AI caught ≥ live − 5 | yes | yes | yes | yes | yes | yes |
| RAID human, 1 % point ≤ 2 % or live + 1 | yes | yes | **no** | yes | yes | yes |
| RAID human, 5 % point ≤ 7 % or live + 2 | yes | yes | **no** | yes | yes | yes |
| polished AI ≥ live − 6 | yes | yes | yes | **no** | **no** | yes |
| humanised AI ≥ live + 5 | **no** | yes | yes | yes | yes | yes |
| humanised human ≤ 7.0 % | yes | yes | yes | yes | yes | yes |

## Reported outside the rule

| | A | H16 | H17 | H18 | mean3 | H14 | H15 | mean5 | V2 |
|---|---|---|---|---|---|---|---|---|---|
| polished AI, without Claude-instant | 84.0 | 85.7 | 86.0 | 79.4 | 83.7 | 80.1 | 86.0 | 83.4 | 84.7 |
| check 5 without Claude-instant (≥ live − 3) | yes | yes | yes | **no** | yes | **no** | yes | yes | yes |

| | A | H16 | H17 | H18 | H14 | H15 | V2 |
|---|---|---|---|---|---|---|---|
| RAID human, 1 % point, widened clean + attacked (n 2214) | 1.2 (27) | 1.6 (35) | 2.5 (56) | 1.3 (29) | 1.0 (22) | 1.4 (32) | 0.9 (21) |
| RAID human, 5 % point, widened clean + attacked (n 2214) | 4.4 (97) | 6.8 (151) | 7.8 (172) | 6.7 (148) | 6.0 (132) | 5.1 (113) | 6.5 (145) |
| RAID human, 1 % point, widened clean only (n 224, the same texts as check 4) | 0.4 | 0.9 | 2.2 | 0.4 | 0.4 | 0.9 | 0.4 |
| RAID human, 5 % point, widened clean only | 3.6 | 6.7 | 8.0 | 6.7 | 5.4 | 4.9 | 6.7 |
| humanised human, 5 % point | 9.2 | 5.3 | 5.3 | 5.3 | 3.9 | 6.6 | 3.9 |
| fresh pool humans, 1 % point (n 1000) | 0.3 | 0.2 | 0.6 | 0.2 | 0.3 | 0.3 | 0.4 |
| fresh pool humans, 5 % point | 2.0 | 0.6 | 1.1 | 0.7 | 0.9 | 0.8 | 1.0 |
| polished human, 5 % point | 25.8 | 9.2 | 6.4 | 6.4 | 7.7 | 6.5 | 8.0 |
| our own polished calibration texts | 22.2 | 1.7 | 1.4 | 1.2 | 0.7 | 1.7 | 1.0 |
| Unedited AI (n 716) | 82.3 | 84.8 | 84.5 | 80.0 | 82.7 | 82.5 | 81.1 |
| Polished AI (n 805) | 72.9 | 72.3 | 71.4 | 63.4 | 65.3 | 71.1 | 67.8 |
| Back-translated AI (n 820) | 11.6 | 32.2 | 45.4 | 26.8 | 23.7 | 35.0 | 32.1 |
| DIPPER-paraphrased AI (n 786) | 79.0 | 82.1 | 83.1 | 78.8 | 77.5 | 80.3 | 81.4 |
| AI from example abstracts (n 810) | 57.0 | 60.0 | 60.2 | 53.5 | 56.2 | 57.8 | 56.0 |
| SICO-prompted AI (n 799) | 79.6 | 84.1 | 85.6 | 78.1 | 82.5 | 83.1 | 80.6 |
| Polished human (n 871) | 6.7 | 3.7 | 3.1 | 1.4 | 1.8 | 2.3 | 1.5 |

## Spread between seeds (highest minus lowest, points)

| | H16-H18 | all five |
|---|---|---|
| polished human | 2.3 | 2.3 |
| edited AI | 13.4 | 13.4 |
| unedited AI | 4.7 | 4.7 |
| polished AI | 8.9 | 8.9 |
| RAID AI caught | 2.7 | 2.7 |
| RAID human, 5 % point (224 clean) | 1.3 | 3.1 |
| humanised AI | 17.5 | 17.5 |
| humanised human | 2.6 | 2.6 |

