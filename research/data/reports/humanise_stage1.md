# Humanised AI text, stage 1: choosing part

Rules: docs sections 17.6, 17.13 and 17.21, fixed before any scoring. Candidates R-last and R-sel, seeds 14 and 15 (H14 = R-last seed 14, H14sel = R-sel seed 14, ...). A is the live model (2026.12.4) as deployed; V2 is last round's run; Av2 is A on version 2 windows. % flagged as AI at each model's own 1 % point unless stated. No final-test text and no test set B was scored.

**Eligible (both seeds pass all seven checks):** R-last no, R-sel no. **Chosen: none, 2026.12.4 stays.**

| | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| **polished human** (n 871) | 6.7 | 1.8 | 1.8 | 2.3 | 2.3 | 1.5 | 7.8 |
| **edited AI, mean of six kinds** | 46.4 | 62.1 | 62.1 | 68.9 | 68.9 | 67.0 | 46.9 |
| change against live, 95 % interval | +0.0 to +0.0 | +14.2 to +17.4 | +14.2 to +17.4 | +21.1 to +24.1 | +21.1 to +24.1 | +19.2 to +22.1 | +0.4 to +0.8 |
| **unedited AI** | 82.3 | 82.7 | 82.7 | 82.5 | 82.5 | 81.1 | 83.1 |
| **polished AI** | 72.9 | 65.3 | 65.3 | 71.1 | 71.1 | 67.8 | 75.9 |
| RAID abstracts (choose half), AUROC | 0.9847 | 0.9841 | 0.9841 | 0.9835 | 0.9835 | 0.9852 | 0.9847 |
| RAID AI caught | 85.0 | 87.4 | 87.4 | 87.2 | 87.2 | 85.6 | 85.0 |
| RAID human, 1 % point | 0.4 | 0.4 | 0.4 | 0.9 | 0.9 | 0.4 | 0.4 |
| RAID human, 5 % point | 3.6 | 5.4 | 5.4 | 4.9 | 4.9 | 6.7 | 3.6 |
| **humanised AI** (n 120) | 38.3 | 71.7 | 71.7 | 77.5 | 77.5 | 63.3 | 38.3 |
| change against live, 95 % interval | +0.0 to +0.0 | +23.3 to +43.3 | +23.3 to +43.3 | +29.2 to +49.2 | +29.2 to +49.2 | +14.2 to +35.8 | +0.0 to +0.0 |
| **humanised human** (n 76) | 3.9 | 1.3 | 1.3 | 0.0 | 0.0 | 1.3 | 3.9 |
| polished human at the 1 % point ≤ 5.0 % | **no** | yes | yes | yes | yes | yes | **no** |
| edited AI ≥ live + 5 points, 95 % interval above 0 | **no** | yes | yes | yes | yes | yes | **no** |
| unedited AI ≥ live − 3 points | yes | yes | yes | yes | yes | yes | yes |
| RAID AUROC ≥ live − 0.005 | yes | yes | yes | yes | yes | yes | yes |
| RAID AI caught ≥ live − 3 points | yes | yes | yes | yes | yes | yes | yes |
| RAID human, 1 % point ≤ 1 % or live's rate | yes | yes | yes | yes | yes | yes | yes |
| RAID human, 5 % point ≤ 5 % or live's rate | yes | **no** | **no** | yes | yes | **no** | yes |
| polished AI ≥ live − 3 points | yes | **no** | **no** | yes | yes | **no** | yes |
| humanised AI ≥ live + 10 points, 95 % interval above 0 | **no** | yes | yes | yes | yes | yes | **no** |
| humanised human at the 1 % point ≤ 5.0 % | yes | yes | yes | yes | yes | yes | yes |
| **all seven checks** | no | no | no | yes | yes | no | no |

## Reported outside the rule

| | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| polished AI, with Claude-instant (check 5 as fixed) | 72.9 | 65.3 | 65.3 | 71.1 | 71.1 | 67.8 | 75.9 |
| polished AI, without Claude-instant | 84.0 | 80.1 | 80.1 | 86.0 | 86.0 | 84.7 | 88.0 |
| check 5 without Claude-instant (≥ live − 3) | yes | **no** | **no** | yes | yes | yes | yes |
| humanised human, 5 % point | 9.2 | 3.9 | 3.9 | 6.6 | 6.6 | 3.9 | 9.2 |
| fresh pool humans, 1 % point (n 1000) | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.4 | 0.3 |
| fresh pool humans, 5 % point | 2.0 | 0.9 | 0.9 | 0.8 | 0.8 | 1.0 | 2.0 |
| polished human, 5 % point | 25.8 | 7.7 | 7.7 | 6.5 | 6.5 | 8.0 | 29.3 |
| our own polished calibration texts | 22.2 | 0.7 | 0.7 | 1.7 | 1.7 | 1.0 | 22.2 |
| Unedited AI (n 716) | 82.3 | 82.7 | 82.7 | 82.5 | 82.5 | 81.1 | 83.1 |
| Polished AI (n 805) | 72.9 | 65.3 | 65.3 | 71.1 | 71.1 | 67.8 | 75.9 |
| Back-translated AI (n 820) | 11.6 | 23.7 | 23.7 | 35.0 | 35.0 | 32.1 | 11.6 |
| DIPPER-paraphrased AI (n 786) | 79.0 | 77.5 | 77.5 | 80.3 | 80.3 | 81.4 | 79.0 |
| AI from example abstracts (n 810) | 57.0 | 56.2 | 56.2 | 57.8 | 57.8 | 56.0 | 58.9 |
| SICO-prompted AI (n 799) | 79.6 | 82.5 | 82.5 | 83.1 | 83.1 | 80.6 | 80.1 |
| Polished human (n 871) | 6.7 | 1.8 | 1.8 | 2.3 | 2.3 | 1.5 | 7.8 |

## Humanised AI caught, by group (1 % point)

| group | n | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|---|
| all | 120 | 38.3 | 71.7 | 71.7 | 77.5 | 77.5 | 63.3 | 38.3 |
| writer claude-sonnet-5.6 | 40 | 35.0 | 67.5 | 67.5 | 80.0 | 80.0 | 67.5 | 35.0 |
| writer gpt-5.4 | 40 | 50.0 | 90.0 | 90.0 | 92.5 | 92.5 | 90.0 | 50.0 |
| writer qwen4-max | 40 | 30.0 | 57.5 | 57.5 | 60.0 | 60.0 | 32.5 | 30.0 |
| humaniser claude-sonnet-5.6 | 42 | 21.4 | 76.2 | 76.2 | 78.6 | 78.6 | 61.9 | 21.4 |
| humaniser gpt-5.4 | 42 | 38.1 | 61.9 | 61.9 | 76.2 | 76.2 | 59.5 | 38.1 |
| humaniser gpt-5.4-nano | 36 | 58.3 | 77.8 | 77.8 | 77.8 | 77.8 | 69.4 | 58.3 |
| prompt H5 | 64 | 54.7 | 75.0 | 75.0 | 84.4 | 84.4 | 67.2 | 54.7 |
| prompt H6 | 56 | 19.6 | 67.9 | 67.9 | 69.6 | 69.6 | 58.9 | 19.6 |
| seen humanisers | 84 | 29.8 | 69.0 | 69.0 | 77.4 | 77.4 | 60.7 | 29.8 |
| unseen humaniser (gpt-5.4-nano) | 36 | 58.3 | 77.8 | 77.8 | 77.8 | 77.8 | 69.4 | 58.3 |
| similarity < 0.4 | 29 | 69.0 | 86.2 | 86.2 | 96.6 | 96.6 | 82.8 | 69.0 |
| similarity 0.4-0.6 | 61 | 34.4 | 62.3 | 62.3 | 68.9 | 68.9 | 54.1 | 34.4 |
| similarity 0.6-0.8 | 29 | 17.2 | 75.9 | 75.9 | 75.9 | 75.9 | 62.1 | 17.2 |
| similarity ≥ 0.8 | 1 | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 |

## Humanised human flagged, by humaniser (1 % point)

| humaniser | n | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|---|
| claude-sonnet-5.6 | 34 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| gpt-5.4 | 23 | 4.3 | 4.3 | 4.3 | 0.0 | 0.0 | 4.3 | 4.3 |
| gpt-5.4-nano | 19 | 10.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 10.5 |

## Unedited AI, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (186) | 98.4 | 99.5 | 99.5 | 98.9 | 98.9 | 100.0 | 100.0 |
| Claude-instant (180) | 50.0 | 51.1 | 51.1 | 46.7 | 46.7 | 42.8 | 50.0 |
| Google-PaLM (186) | 82.8 | 82.8 | 82.8 | 86.6 | 86.6 | 83.9 | 84.4 |
| Llama-2-70b (164) | 98.8 | 98.2 | 98.2 | 98.8 | 98.8 | 98.8 | 98.8 |

## Polished AI, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (197) | 95.4 | 95.4 | 95.4 | 95.4 | 95.4 | 95.4 | 100.0 |
| Claude-instant (198) | 38.9 | 20.2 | 20.2 | 25.3 | 25.3 | 16.2 | 38.9 |
| Google-PaLM (218) | 66.5 | 56.4 | 56.4 | 68.8 | 68.8 | 65.1 | 70.6 |
| Llama-2-70b (192) | 92.2 | 91.1 | 91.1 | 95.8 | 95.8 | 95.8 | 95.3 |

## Back-translated AI, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (202) | 3.0 | 29.7 | 29.7 | 50.5 | 50.5 | 47.5 | 3.0 |
| Claude-instant (201) | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5 |
| Google-PaLM (222) | 19.4 | 20.3 | 20.3 | 27.5 | 27.5 | 23.4 | 19.4 |
| Llama-2-70b (195) | 23.1 | 44.6 | 44.6 | 62.6 | 62.6 | 57.9 | 23.1 |

## DIPPER-paraphrased AI, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (192) | 98.4 | 97.9 | 97.9 | 100.0 | 100.0 | 99.0 | 98.4 |
| Claude-instant (190) | 38.9 | 34.7 | 34.7 | 37.9 | 37.9 | 43.2 | 38.9 |
| Google-PaLM (218) | 80.3 | 79.4 | 79.4 | 83.5 | 83.5 | 83.9 | 80.3 |
| Llama-2-70b (186) | 98.4 | 97.8 | 97.8 | 99.5 | 99.5 | 99.5 | 98.4 |

## AI from example abstracts, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (207) | 72.0 | 69.1 | 69.1 | 71.0 | 71.0 | 67.1 | 78.3 |
| Claude-instant (202) | 26.7 | 31.2 | 31.2 | 28.2 | 28.2 | 27.2 | 27.2 |
| Google-PaLM (209) | 47.4 | 44.5 | 44.5 | 48.8 | 48.8 | 48.3 | 47.4 |
| Llama-2-70b (192) | 83.3 | 81.2 | 81.2 | 84.4 | 84.4 | 82.8 | 83.9 |

## SICO-prompted AI, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (202) | 99.5 | 99.5 | 99.5 | 100.0 | 100.0 | 99.5 | 100.0 |
| Claude-instant (193) | 33.7 | 40.4 | 40.4 | 40.4 | 40.4 | 31.1 | 33.7 |
| Google-PaLM (217) | 84.3 | 88.9 | 88.9 | 90.8 | 90.8 | 90.3 | 85.7 |
| Llama-2-70b (187) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

## Polished human, by generator

| generator (n) | A | H14 | H14sel | H15 | H15sel | V2 | Av2 |
|---|---|---|---|---|---|---|---|
| ChatGPT (211) | 8.5 | 0.0 | 0.0 | 0.5 | 0.5 | 0.0 | 12.3 |
| Claude-instant (208) | 6.2 | 1.9 | 1.9 | 1.9 | 1.9 | 1.0 | 6.2 |
| Google-PaLM (239) | 4.2 | 2.5 | 2.5 | 2.5 | 2.5 | 2.1 | 4.2 |
| Llama-2-70b (213) | 8.0 | 2.8 | 2.8 | 4.2 | 4.2 | 2.8 | 8.9 |

