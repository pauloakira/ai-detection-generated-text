# Step 3, first part: blends of P14 with the live model, choosing part only

Rules: docs section 14.11. Passed: **PA65**. A is the live model (2026.12.4). % flagged as AI at each model's own 1 % point unless stated. The final-test texts are not scored.

| | A | P14 | PA25 (25 % P14) | PA50 (50 % P14) | PA65 (65 % P14) | PA80 (80 % P14) |
|---|---|---|---|---|---|---|
| **polished human** (n 871) | 6.7 | 1.8 | 2.4 | 2.3 | 2.5 | 2.3 |
| 95 % interval | 4.9 to 8.4 | 0.9 to 2.7 | 1.4 to 3.4 | 1.4 to 3.3 | 1.6 to 3.5 | 1.3 to 3.2 |
| **edited AI, mean of six kinds** | 46.4 | 57.8 | 41.3 | 50.1 | 55.0 | 56.3 |
| change against live, 95 % interval | +0.0 to +0.0 | +10.2 to +12.8 | -5.7 to -4.4 | +2.8 to +4.6 | +7.6 to +9.7 | +8.9 to +11.1 |
| **unedited AI** | 82.3 | 77.7 | 75.8 | 77.8 | 80.0 | 78.4 |
| change against live, 95 % interval | +0.0 to +0.0 | -6.6 to -2.6 | -8.1 to -4.6 | -6.2 to -2.7 | -3.8 to -0.6 | -5.9 to -2.0 |
| polished AI | 72.9 | 62.9 | 64.0 | 65.3 | 66.7 | 65.6 |
| back-translated AI | 11.6 | 18.8 | 9.0 | 13.2 | 16.1 | 17.0 |
| AI from example abstracts | 57.0 | 52.0 | 49.5 | 52.5 | 53.8 | 52.6 |
| SICO-prompted AI | 79.6 | 80.6 | 75.3 | 78.7 | 80.2 | 80.2 |
| DIPPER-paraphrased AI | 79.0 | 77.2 | 71.6 | 76.2 | 78.0 | 77.7 |
| RAID abstracts (choose half), AUROC | 0.9847 | 0.9830 | 0.9846 | 0.9844 | 0.9841 | 0.9836 |
| RAID AI caught | 85.0 | 85.1 | 81.0 | 83.9 | 85.6 | 85.3 |
| RAID human, 1 % point | 0.4 | 0.9 | 0.4 | 0.4 | 0.4 | 0.4 |
| RAID human, 5 % point | 3.6 | 6.7 | 4.9 | 4.9 | 4.5 | 6.2 |
| polished human at the 1 % point ≤ 5.0 % | **no** | yes | yes | yes | yes | yes |
| edited AI ≥ live + 5 points, 95 % interval above 0 | **no** | yes | **no** | **no** | yes | yes |
| unedited AI ≥ live − 3 points | yes | **no** | **no** | **no** | yes | **no** |
| RAID AUROC ≥ live − 0.005 | yes | yes | yes | yes | yes | yes |
| RAID AI caught ≥ live − 3 points | yes | yes | **no** | yes | yes | yes |
| RAID human, 1 % point ≤ 1 % or live's rate | yes | yes | yes | yes | yes | yes |
| RAID human, 5 % point ≤ 5 % or live's rate | yes | **no** | yes | yes | yes | **no** |
| **passes every check** | no | no | no | no | yes | no |

## Unedited AI, by generator

| generator (n) | A | P14 | PA25 | PA50 | PA65 | PA80 |
|---|---|---|---|---|---|---|
| ChatGPT (186) | 98.4 | 99.5 | 98.4 | 100.0 | 100.0 | 100.0 |
| Claude-instant (180) | 50.0 | 31.1 | 31.7 | 32.8 | 38.9 | 32.8 |
| Google-PaLM (186) | 82.8 | 82.3 | 75.8 | 80.6 | 82.8 | 82.3 |
| Llama-2-70b (164) | 98.8 | 98.8 | 98.8 | 98.8 | 99.4 | 99.4 |

## Polished AI, by generator

| generator (n) | A | P14 | PA25 | PA50 | PA65 | PA80 |
|---|---|---|---|---|---|---|
| ChatGPT (197) | 95.4 | 88.3 | 93.4 | 93.4 | 92.9 | 92.4 |
| Claude-instant (198) | 38.9 | 18.2 | 23.2 | 22.2 | 24.7 | 22.2 |
| Google-PaLM (218) | 66.5 | 56.0 | 51.4 | 56.4 | 59.2 | 58.3 |
| Llama-2-70b (192) | 92.2 | 90.6 | 90.1 | 91.1 | 91.7 | 91.1 |

## Back-translated AI, by generator

| generator (n) | A | P14 | PA25 | PA50 | PA65 | PA80 |
|---|---|---|---|---|---|---|
| ChatGPT (202) | 3.0 | 11.4 | 1.5 | 4.5 | 7.9 | 8.9 |
| Claude-instant (201) | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| Google-PaLM (222) | 19.4 | 23.9 | 16.7 | 21.2 | 23.4 | 23.4 |
| Llama-2-70b (195) | 23.1 | 39.5 | 16.9 | 26.2 | 32.3 | 34.9 |
