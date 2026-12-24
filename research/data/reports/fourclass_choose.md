# Four-class retraining, stage 1: choosing part only

Rules: docs sections 16.4 and 16.9. Eligible and chosen: **none**. A is the live model (2026.12.4) as deployed; Av2 is the same weights on version 2 windows, for information. % flagged as AI at each model's own 1 % point unless stated. No final-test text and no test set B was scored.

| | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| what | live | binary control, lr 2e-5 | four-class, lr 2e-5 | four-class, lr 5e-5 | four-class + contrastive, lr 2e-5 | live, v2 |
| **polished human** (n 871) | 6.7 | 0.7 | 2.2 | 1.5 | 1.4 | 7.8 |
| 95 % interval | 4.9 to 8.4 | 0.1 to 1.3 | 1.3 to 3.2 | 0.7 to 2.4 | 0.7 to 2.2 | 6.1 to 9.6 |
| **edited AI, mean of six kinds** | 46.4 | 50.6 | 63.4 | 67.0 | 61.9 | 46.9 |
| change against live, 95 % interval | +0.0 to +0.0 | +2.9 to +5.5 | +15.8 to +18.5 | +19.2 to +22.1 | +14.2 to +17.0 | +0.4 to +0.8 |
| **unedited AI** | 82.3 | 73.6 | 78.9 | 81.1 | 78.2 | 83.1 |
| change against live, 95 % interval | +0.0 to +0.0 | -10.9 to -6.4 | -5.6 to -1.2 | -3.1 to +1.0 | -6.5 to -1.7 | +0.3 to +1.6 |
| Unedited AI (n 716) | 82.3 | 73.6 | 78.9 | 81.1 | 78.2 | 83.1 |
| Polished AI (n 805) | 72.9 | 56.6 | 63.0 | 67.8 | 63.0 | 75.9 |
| Back-translated AI (n 820) | 11.6 | 11.7 | 23.3 | 32.1 | 19.9 | 11.6 |
| DIPPER-paraphrased AI (n 786) | 79.0 | 69.2 | 76.8 | 81.4 | 74.6 | 79.0 |
| AI from example abstracts (n 810) | 57.0 | 44.8 | 52.5 | 56.0 | 52.2 | 58.9 |
| SICO-prompted AI (n 799) | 79.6 | 74.2 | 81.1 | 80.6 | 81.1 | 80.1 |
| abstract (n 345) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_human (n 861) | 0.0 | 0.0 | 0.2 | 0.0 | 0.2 | 0.0 |
| adversarial_character_llm (n 804) | 39.2 | 66.2 | 82.7 | 80.1 | 80.8 | 39.3 |
| adversarial_character_word_human (n 871) | 0.0 | 0.0 | 0.1 | 0.0 | 0.3 | 0.0 |
| adversarial_character_word_llm (n 783) | 51.9 | 60.7 | 77.3 | 76.8 | 76.0 | 52.0 |
| adversarial_word_human (n 871) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_word_llm (n 796) | 23.6 | 38.9 | 57.5 | 63.6 | 57.2 | 23.7 |
| paraphrase_back_translation_human (n 865) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| paraphrase_dipper_human (n 869) | 2.9 | 1.2 | 2.1 | 2.4 | 1.0 | 2.9 |
| polished human, without the polish limit on the threshold | 6.7 | 0.7 | 2.2 | 1.5 | 1.4 | 7.8 |
| polished human, 5 % point | 25.8 | 9.8 | 7.8 | 8.0 | 7.1 | 29.3 |
| our own polished calibration texts | 22.2 | 0.5 | 0.7 | 1.0 | 0.5 | 22.2 |
| RAID abstracts (choose half), AUROC | 0.9847 | 0.9838 | 0.9797 | 0.9852 | 0.9718 | 0.9847 |
| RAID AI caught | 85.0 | 81.1 | 84.6 | 85.6 | 77.7 | 85.0 |
| RAID human, 1 % point | 0.4 | 0.4 | 0.9 | 0.4 | 0.9 | 0.4 |
| RAID human, 5 % point | 3.6 | 5.8 | 7.6 | 6.7 | 7.1 | 3.6 |
| polished human at the 1 % point ≤ 5.0 % | **no** | yes | yes | yes | yes | **no** |
| edited AI ≥ live + 5 points, 95 % interval above 0 | **no** | **no** | yes | yes | yes | **no** |
| unedited AI ≥ live − 3 points | yes | **no** | **no** | yes | **no** | yes |
| RAID AUROC ≥ live − 0.005 | yes | yes | **no** | yes | **no** | yes |
| RAID AI caught ≥ live − 3 points | yes | **no** | yes | yes | **no** | yes |
| RAID human, 1 % point ≤ 1 % or live's rate | yes | yes | yes | yes | yes | yes |
| RAID human, 5 % point ≤ 5 % or live's rate | yes | **no** | **no** | **no** | **no** | yes |
| polished AI ≥ live − 3 points | yes | **no** | **no** | **no** | **no** | yes |
| **eligible (every check)** | no | no | no | no | no | no |

## Unedited AI, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (186) | 98.4 | 98.4 | 98.9 | 100.0 | 98.9 | 100.0 |
| Claude-instant (180) | 50.0 | 22.2 | 37.2 | 42.8 | 40.0 | 50.0 |
| Google-PaLM (186) | 82.8 | 77.4 | 81.7 | 83.9 | 76.9 | 84.4 |
| Llama-2-70b (164) | 98.8 | 97.6 | 98.8 | 98.8 | 98.2 | 98.8 |

## Polished AI, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (197) | 95.4 | 87.8 | 83.2 | 95.4 | 91.9 | 100.0 |
| Claude-instant (198) | 38.9 | 9.6 | 22.7 | 16.2 | 25.3 | 38.9 |
| Google-PaLM (218) | 66.5 | 43.6 | 54.6 | 65.1 | 45.4 | 70.6 |
| Llama-2-70b (192) | 92.2 | 88.0 | 93.2 | 95.8 | 92.2 | 95.3 |

## Back-translated AI, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (202) | 3.0 | 7.4 | 17.3 | 47.5 | 25.7 | 3.0 |
| Claude-instant (201) | 0.5 | 0.0 | 0.5 | 1.0 | 1.5 | 0.5 |
| Google-PaLM (222) | 19.4 | 15.3 | 27.0 | 23.4 | 15.8 | 19.4 |
| Llama-2-70b (195) | 23.1 | 24.1 | 48.7 | 57.9 | 37.4 | 23.1 |

## DIPPER-paraphrased AI, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (192) | 98.4 | 97.9 | 99.0 | 99.0 | 98.4 | 98.4 |
| Claude-instant (190) | 38.9 | 16.8 | 30.5 | 43.2 | 33.2 | 38.9 |
| Google-PaLM (218) | 80.3 | 67.9 | 78.4 | 83.9 | 72.5 | 80.3 |
| Llama-2-70b (186) | 98.4 | 94.6 | 99.5 | 99.5 | 94.6 | 98.4 |

## AI from example abstracts, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (207) | 72.0 | 59.9 | 63.8 | 67.1 | 64.7 | 78.3 |
| Claude-instant (202) | 26.7 | 8.9 | 22.3 | 27.2 | 28.2 | 27.2 |
| Google-PaLM (209) | 47.4 | 38.3 | 43.5 | 48.3 | 40.7 | 47.4 |
| Llama-2-70b (192) | 83.3 | 73.4 | 81.8 | 82.8 | 76.6 | 83.9 |

## SICO-prompted AI, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (202) | 99.5 | 95.5 | 99.0 | 99.5 | 98.0 | 100.0 |
| Claude-instant (193) | 33.7 | 21.8 | 37.8 | 31.1 | 43.0 | 33.7 |
| Google-PaLM (217) | 84.3 | 79.7 | 86.6 | 90.3 | 82.9 | 85.7 |
| Llama-2-70b (187) | 100.0 | 98.9 | 100.0 | 100.0 | 100.0 | 100.0 |

## Polished human, by generator

| generator (n) | A | V0 | V1 | V2 | V3 | Av2 |
|---|---|---|---|---|---|---|
| ChatGPT (211) | 8.5 | 0.0 | 0.5 | 0.0 | 0.5 | 12.3 |
| Claude-instant (208) | 6.2 | 1.0 | 3.4 | 1.0 | 1.9 | 6.2 |
| Google-PaLM (239) | 4.2 | 0.8 | 2.1 | 2.1 | 1.3 | 4.2 |
| Llama-2-70b (213) | 8.0 | 0.9 | 2.8 | 2.8 | 1.9 | 8.9 |
