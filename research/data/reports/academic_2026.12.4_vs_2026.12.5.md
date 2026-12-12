# Academic text: calibration 2026.12.4 → 2026.12.5

Thresholds (fused scale): 1 % point 0.9855 → 0.9885; 5 % point 0.9566 → 0.9783. The two calibrations use different ModernBERT weights, so AUROC moves too (shown old → new where it differs); both sides are scored on the same texts and windows. Each cell is old → new. Benchmarks: independent view (runs `offline-2026.12.3` → `offline-2026.12.5`, no model run). Human FPR on the benchmarks uses clean humans of the same subset.

> **Correction (2026-12-12).** In section 3, the `drlx:*` and `new genres` rows are **not valid for 2026.12.5**. The logits of those extra human windows came from the 2026.12.4 model (`drlx_extra.parquet`), not from the new one, so the right-hand numbers are old scores under the new calibration. The left-hand numbers, the thresholds and every academic row are unaffected. `pipeline.train` now refuses to mix two models' scores.

## 1. Benchmarks, academic subsets

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| RAID abstracts | 517 / 20694 | 0.985 → 0.982 | 84.6% → 82.7% | 0.6% → 0.4% | 92.7% → 91.6% | 4.8% → 4.1% |
| DetectRL arXiv | 7522 / 6532 | 0.953 → 0.948 | 61.8% → 57.0% | 0.0% → 0.0% | 77.4% → 73.4% | 0.7% → 0.2% |
| MAGE SciGen (not independent) | 2524 / 2239 | 0.992 → 0.992 | 79.0% → 73.6% | 0.5% → 0.3% | 94.4% → 91.6% | 4.0% → 2.5% |
| MAGE PubMedQA, GPT-4 OOD (not independent) | 200 / 600 | 0.771 → 0.759 | 31.8% → 26.5% | 0.0% → 1.0% | 43.5% → 39.3% | 6.0% → 7.0% |

### RAID abstracts

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 517 / 1797 | 0.987 → 0.985 | 86.6% → 85.6% | 0.6% → 0.4% | 94.0% → 93.4% | 4.8% → 4.1% |
| article_deletion | 517 / 1605 | 0.971 → 0.966 | 80.0% → 77.5% | 0.6% → 0.4% | 87.9% → 86.4% | 4.8% → 4.1% |
| clean | 517 / 1696 | 0.990 → 0.988 | 88.9% → 88.1% | 0.6% → 0.4% | 95.2% → 94.8% | 4.8% → 4.1% |
| homoglyph | 517 / 1780 | 0.992 → 0.991 | 88.8% → 88.0% | 0.6% → 0.4% | 95.7% → 95.1% | 4.8% → 4.1% |
| insert_paragraphs | 517 / 1698 | 0.991 → 0.989 | 88.6% → 86.7% | 0.6% → 0.4% | 94.8% → 94.5% | 4.8% → 4.1% |
| number | 517 / 1673 | 0.990 → 0.987 | 87.7% → 86.8% | 0.6% → 0.4% | 94.6% → 94.1% | 4.8% → 4.1% |
| paraphrased | 517 / 1748 | 0.978 → 0.970 | 75.2% → 70.1% | 0.6% → 0.4% | 88.4% → 85.0% | 4.8% → 4.1% |
| perplexity_misspelling | 517 / 1725 | 0.986 → 0.984 | 85.9% → 84.3% | 0.6% → 0.4% | 92.8% → 91.9% | 4.8% → 4.1% |
| synonym | 517 / 1769 | 0.976 → 0.970 | 75.1% → 71.8% | 0.6% → 0.4% | 88.2% → 85.1% | 4.8% → 4.1% |
| upper_lower | 517 / 1749 | 0.981 → 0.977 | 82.1% → 79.4% | 0.6% → 0.4% | 90.7% → 89.6% | 4.8% → 4.1% |
| whitespace | 517 / 1797 | 0.991 → 0.989 | 88.3% → 87.2% | 0.6% → 0.4% | 95.3% → 94.8% | 4.8% → 4.1% |
| zero_width_space | 517 / 1657 | 0.991 → 0.988 | 88.6% → 87.4% | 0.6% → 0.4% | 94.8% → 94.3% | 4.8% → 4.1% |

Human text after an attack (should not be flagged):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| alternative_spelling | 273 | 0.4% → 0.4% | 4.4% → 2.9% |
| article_deletion | 276 | 0.0% → 0.0% | 0.7% → 0.4% |
| homoglyph | 285 | 0.7% → 0.7% | 5.6% → 4.9% |
| insert_paragraphs | 279 | 0.4% → 0.0% | 4.7% → 3.6% |
| number | 293 | 0.3% → 0.3% | 5.1% → 4.1% |
| paraphrase | 277 | 9.7% → 10.8% | 28.9% → 29.6% |
| perplexity_misspelling | 293 | 0.7% → 0.3% | 3.4% → 2.4% |
| synonym | 290 | 0.0% → 0.0% | 0.0% → 0.3% |
| upper_lower | 285 | 0.0% → 0.0% | 2.1% → 2.5% |
| whitespace | 287 | 0.0% → 0.0% | 4.5% → 3.1% |
| zero_width_space | 273 | 0.7% → 0.7% | 5.9% → 4.0% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 7 / 4515 | 0.991 → 0.979 | 84.9% → 81.7% | 0.0% → 0.0% | 94.0% → 92.5% | 0.0% → 0.0% |
| 101-200 | 377 / 9479 | 0.983 → 0.980 | 85.1% → 83.7% | 0.5% → 0.5% | 92.9% → 91.8% | 5.8% → 4.8% |
| >200 | 133 / 6700 | 0.989 → 0.987 | 83.8% → 82.1% | 0.8% → 0.0% | 91.6% → 90.7% | 2.3% → 2.3% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| chatgpt | 517 / 1208 | 0.999 → 0.997 | 96.9% → 95.6% | 0.6% → 0.4% | 99.3% → 98.6% | 4.8% → 4.1% |
| cohere | 517 / 1166 | 0.944 → 0.938 | 45.5% → 45.5% | 0.6% → 0.4% | 71.5% → 69.2% | 4.8% → 4.1% |
| cohere-chat | 517 / 1216 | 0.986 → 0.983 | 83.8% → 82.2% | 0.6% → 0.4% | 92.4% → 91.3% | 4.8% → 4.1% |
| gpt2 | 517 / 2453 | 0.986 → 0.979 | 82.0% → 78.6% | 0.6% → 0.4% | 92.0% → 89.8% | 4.8% → 4.1% |
| gpt3 | 517 / 1231 | 0.993 → 0.991 | 84.8% → 82.6% | 0.6% → 0.4% | 96.9% → 95.7% | 4.8% → 4.1% |
| gpt4 | 517 / 1194 | 0.976 → 0.963 | 75.6% → 71.9% | 0.6% → 0.4% | 87.7% → 83.3% | 4.8% → 4.1% |
| llama-chat | 517 / 2421 | 0.999 → 0.998 | 98.1% → 97.1% | 0.6% → 0.4% | 99.4% → 99.1% | 4.8% → 4.1% |
| mistral | 517 / 2509 | 0.969 → 0.968 | 74.7% → 73.7% | 0.6% → 0.4% | 85.3% → 86.0% | 4.8% → 4.1% |
| mistral-chat | 517 / 2454 | 0.997 → 0.995 | 94.8% → 92.4% | 0.6% → 0.4% | 98.8% → 97.6% | 4.8% → 4.1% |
| mpt | 517 / 2468 | 0.979 → 0.973 | 79.7% → 77.4% | 0.6% → 0.4% | 89.3% → 88.2% | 4.8% → 4.1% |
| mpt-chat | 517 / 2374 | 0.998 → 0.997 | 96.5% → 95.1% | 0.6% → 0.4% | 99.3% → 98.6% | 4.8% → 4.1% |

### DetectRL arXiv

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| LLM-polished | 7522 / 564 | 0.984 → 0.984 | 77.8% → 71.1% | 0.0% → 0.0% | 90.1% → 84.9% | 0.7% → 0.2% |
| back-translated | 7522 / 563 | 0.754 → 0.671 | 10.3% → 2.8% | 0.0% → 0.0% | 26.5% → 15.6% | 0.7% → 0.2% |
| character / word perturbation | 7522 / 1663 | 0.928 → 0.942 | 40.2% → 31.1% | 0.0% → 0.0% | 65.5% → 58.2% | 0.7% → 0.2% |
| clean | 7522 / 1985 | 0.994 → 0.990 | 81.9% → 77.2% | 0.0% → 0.0% | 92.5% → 90.3% | 0.7% → 0.2% |
| paraphrased (DIPPER) | 7522 / 556 | 0.993 → 0.994 | 78.1% → 77.3% | 0.0% → 0.0% | 89.2% → 87.6% | 0.7% → 0.2% |
| prompt attack | 7522 / 1201 | 0.980 → 0.978 | 67.7% → 68.9% | 0.0% → 0.0% | 81.7% → 81.5% | 0.7% → 0.2% |

Human text after an attack (should not be flagged):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| human, LLM-polished | 323 | 6.2% → 14.6% | 25.4% → 31.6% |
| human, back-translated | 335 | 0.0% → 0.0% | 0.0% → 0.6% |
| human, paraphrased (DIPPER) | 251 | 0.8% → 2.0% | 15.5% → 13.5% |
| human, perturbed | 993 | 0.0% → 0.0% | 0.0% → 0.0% |
| paraphrase_dipper_llm | 17 | 76.5% → 70.6% | 94.1% → 82.4% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 182 / 856 | 0.931 → 0.905 | 66.0% → 59.2% | 0.0% → 0.0% | 83.3% → 75.7% | 6.6% → 4.4% |
| 101-200 | 5481 / 4426 | 0.948 → 0.945 | 59.7% → 58.5% | 0.0% → 0.0% | 76.4% → 73.0% | 0.7% → 0.2% |
| >200 | 1859 / 1250 | 0.957 → 0.947 | 66.2% → 50.2% | 0.0% → 0.0% | 77.3% → 73.0% | 0.1% → 0.0% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| ChatGPT | 7522 / 1628 | 0.972 → 0.962 | 74.5% → 68.5% | 0.0% → 0.0% | 86.2% → 83.8% | 0.7% → 0.2% |
| Claude-instant | 7522 / 1632 | 0.876 → 0.883 | 26.7% → 29.3% | 0.0% → 0.0% | 48.5% → 46.5% | 0.7% → 0.2% |
| Google-PaLM | 7522 / 1648 | 0.975 → 0.965 | 65.3% → 58.1% | 0.0% → 0.0% | 82.6% → 76.5% | 0.7% → 0.2% |
| Llama-2-70b | 7522 / 1603 | 0.990 → 0.983 | 81.3% → 73.0% | 0.0% → 0.0% | 92.9% → 87.4% | 0.7% → 0.2% |

### MAGE SciGen (not independent)

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| clean | 2524 / 2239 | 0.992 → 0.992 | 79.0% → 73.6% | 0.5% → 0.3% | 94.4% → 91.6% | 4.0% → 2.5% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 321 / 784 | 0.962 → 0.965 | 62.1% → 53.8% | 1.6% → 0.9% | 90.6% → 86.0% | 13.4% → 7.2% |
| 101-200 | 1605 / 610 | 0.995 → 0.993 | 83.9% → 78.9% | 0.4% → 0.2% | 95.4% → 93.6% | 3.2% → 2.3% |
| >200 | 598 / 845 | 0.998 → 0.998 | 91.0% → 88.0% | 0.2% → 0.0% | 97.2% → 95.3% | 1.2% → 0.5% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 13B | 2524 / 81 | 0.992 → 0.986 | 77.8% → 71.6% | 0.5% → 0.3% | 90.1% → 86.4% | 4.0% → 2.5% |
| 30B | 2524 / 92 | 0.982 → 0.981 | 65.2% → 59.8% | 0.5% → 0.3% | 89.1% → 82.6% | 4.0% → 2.5% |
| 65B | 2524 / 93 | 0.988 → 0.986 | 69.9% → 61.3% | 0.5% → 0.3% | 88.2% → 87.1% | 4.0% → 2.5% |
| 7B | 2524 / 89 | 0.993 → 0.992 | 79.8% → 70.8% | 0.5% → 0.3% | 95.5% → 89.9% | 4.0% → 2.5% |
| GLM130B | 2524 / 76 | 0.994 → 0.992 | 77.6% → 77.6% | 0.5% → 0.3% | 96.1% → 94.7% | 4.0% → 2.5% |
| bloom_7b | 2524 / 65 | 0.999 → 0.999 | 96.9% → 93.8% | 0.5% → 0.3% | 100.0% → 100.0% | 4.0% → 2.5% |
| flan_t5_base | 2524 / 93 | 0.989 → 0.992 | 64.5% → 58.1% | 0.5% → 0.3% | 93.5% → 89.2% | 4.0% → 2.5% |
| flan_t5_large | 2524 / 94 | 0.987 → 0.988 | 57.4% → 46.8% | 0.5% → 0.3% | 89.4% → 85.1% | 4.0% → 2.5% |
| flan_t5_small | 2524 / 93 | 0.986 → 0.988 | 57.0% → 49.5% | 0.5% → 0.3% | 88.2% → 87.1% | 4.0% → 2.5% |
| flan_t5_xl | 2524 / 86 | 0.978 → 0.981 | 51.2% → 40.7% | 0.5% → 0.3% | 83.7% → 80.2% | 4.0% → 2.5% |
| flan_t5_xxl | 2524 / 94 | 0.996 → 0.997 | 79.8% → 76.6% | 0.5% → 0.3% | 96.8% → 97.9% | 4.0% → 2.5% |
| gpt-3.5-trubo | 2524 / 95 | 0.999 → 0.997 | 94.7% → 90.5% | 0.5% → 0.3% | 98.9% → 96.8% | 4.0% → 2.5% |
| gpt_j | 2524 / 54 | 0.999 → 0.998 | 94.4% → 94.4% | 0.5% → 0.3% | 100.0% → 98.1% | 4.0% → 2.5% |
| gpt_neox | 2524 / 36 | 0.999 → 0.998 | 88.9% → 86.1% | 0.5% → 0.3% | 100.0% → 97.2% | 4.0% → 2.5% |
| opt_1.3b | 2524 / 85 | 0.995 → 0.993 | 89.4% → 82.4% | 0.5% → 0.3% | 96.5% → 92.9% | 4.0% → 2.5% |
| opt_125m | 2524 / 78 | 0.973 → 0.976 | 66.7% → 57.7% | 0.5% → 0.3% | 84.6% → 76.9% | 4.0% → 2.5% |
| opt_13b | 2524 / 75 | 0.999 → 0.998 | 94.7% → 93.3% | 0.5% → 0.3% | 98.7% → 97.3% | 4.0% → 2.5% |
| opt_2.7b | 2524 / 86 | 0.999 → 0.998 | 96.5% → 96.5% | 0.5% → 0.3% | 98.8% → 96.5% | 4.0% → 2.5% |
| opt_30b | 2524 / 86 | 1.000 → 1.000 | 98.8% → 98.8% | 0.5% → 0.3% | 100.0% → 100.0% | 4.0% → 2.5% |
| opt_350m | 2524 / 83 | 0.998 → 0.998 | 90.4% → 88.0% | 0.5% → 0.3% | 98.8% → 97.6% | 4.0% → 2.5% |
| opt_6.7b | 2524 / 85 | 0.995 → 0.995 | 83.5% → 81.2% | 0.5% → 0.3% | 96.5% → 94.1% | 4.0% → 2.5% |
| opt_iml_30b | 2524 / 87 | 0.996 → 0.996 | 88.5% → 86.2% | 0.5% → 0.3% | 96.6% → 95.4% | 4.0% → 2.5% |
| opt_iml_max_1.3b | 2524 / 94 | 0.992 → 0.988 | 80.9% → 69.1% | 0.5% → 0.3% | 90.4% → 87.2% | 4.0% → 2.5% |
| t0_11b | 2524 / 94 | 0.993 → 0.991 | 71.3% → 62.8% | 0.5% → 0.3% | 95.7% → 92.6% | 4.0% → 2.5% |
| t0_3b | 2524 / 94 | 0.993 → 0.993 | 70.2% → 60.6% | 0.5% → 0.3% | 95.7% → 90.4% | 4.0% → 2.5% |
| text-davinci-002 | 2524 / 59 | 0.989 → 0.985 | 69.5% → 71.2% | 0.5% → 0.3% | 93.2% → 86.4% | 4.0% → 2.5% |
| text-davinci-003 | 2524 / 92 | 0.999 → 0.999 | 95.7% → 89.1% | 0.5% → 0.3% | 100.0% → 98.9% | 4.0% → 2.5% |

### MAGE PubMedQA, GPT-4 OOD (not independent)

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| clean | 200 / 200 | 0.980 → 0.961 | 75.5% → 66.0% | 0.0% → 1.0% | 89.5% → 84.0% | 6.0% → 7.0% |
| paraphrased (GPT-3.5) | 200 / 400 | 0.667 → 0.659 | 10.0% → 6.8% | 0.0% → 1.0% | 20.5% → 17.0% | 6.0% → 7.0% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 3 / 74 | 1.000 | 52.7% → 39.2% | 0.0% → 0.0% | 70.3% → 63.5% | 0.0% → 0.0% |
| 101-200 | 197 / 361 | 0.703 → 0.705 | 24.7% → 21.1% | 0.0% → 1.0% | 34.1% → 31.3% | 6.1% → 7.1% |
| >200 | 0 / 165 | – | 38.2% → 32.7% | – → – | 52.1% → 46.1% | – → – |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| gpt4 | 200 / 200 | 0.980 → 0.961 | 75.5% → 66.0% | 0.0% → 1.0% | 89.5% → 84.0% | 6.0% → 7.0% |
| gpt4_para | 200 / 200 | 0.807 → 0.751 | 18.5% → 13.0% | 0.0% → 1.0% | 35.5% → 27.5% | 6.0% → 7.0% |
| human_para | 200 / 200 | 0.526 → 0.566 | 1.5% → 0.5% | 0.0% → 1.0% | 5.5% → 6.5% | 6.0% → 7.0% |

## 2. Our academic held-out sets (windows)

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| in-domain test (academic) | 8247 / 7682 | 0.998 → 0.998 | 87.6% → 88.4% | 0.1% → 0.1% | 95.2% → 95.1% | 0.8% → 0.5% |
| unseen domain (academic, held-out half) | 1468 / 1292 | 1.000 → 1.000 | 88.9% → 95.7% | 0.0% → 0.0% | 95.1% → 98.1% | 0.1% → 0.0% |
| unseen generator (academic) | 8247 / 5599 | 0.999 → 0.999 | 91.0% → 92.9% | 0.1% → 0.1% | 96.3% → 96.6% | 0.8% → 0.5% |
| adversarial (academic), all | 8247 / 10431 | 0.985 → 0.989 | 76.6% → 75.0% | 0.1% → 0.1% | 85.5% → 84.8% | 0.8% → 0.5% |
| adversarial: article_deletion | 8247 / 1034 | 0.994 → 0.993 | 79.2% → 75.5% | 0.1% → 0.1% | 87.0% → 84.6% | 0.8% → 0.5% |
| adversarial: homoglyph | 8247 / 1051 | 0.998 → 0.998 | 87.2% → 86.2% | 0.1% → 0.1% | 94.1% → 93.9% | 0.8% → 0.5% |
| adversarial: llm_polishing | 8247 / 1034 | 1.000 → 1.000 | 97.2% → 98.5% | 0.1% → 0.1% | 99.6% → 99.9% | 0.8% → 0.5% |
| adversarial: paraphrase | 8247 / 1025 | 0.995 → 0.995 | 74.1% → 68.2% | 0.1% → 0.1% | 88.7% → 85.3% | 0.8% → 0.5% |
| adversarial: paraphrase_decoder | 8247 / 1000 | 0.874 → 0.920 | 11.2% → 15.2% | 0.1% → 0.1% | 24.6% → 30.0% | 0.8% → 0.5% |
| adversarial: perplexity_misspelling | 8247 / 1058 | 0.997 → 0.998 | 85.3% → 82.6% | 0.1% → 0.1% | 93.6% → 92.3% | 0.8% → 0.5% |
| adversarial: synonym | 8247 / 1056 | 0.994 → 0.994 | 73.5% → 70.2% | 0.1% → 0.1% | 86.7% → 83.4% | 0.8% → 0.5% |
| adversarial: upper_lower | 8247 / 1063 | 0.996 → 0.996 | 82.5% → 79.8% | 0.1% → 0.1% | 90.2% → 89.8% | 0.8% → 0.5% |
| adversarial: whitespace | 8247 / 1055 | 0.997 → 0.998 | 85.6% → 85.0% | 0.1% → 0.1% | 93.4% → 92.6% | 0.8% → 0.5% |
| adversarial: zero_width_space | 8247 / 1055 | 0.998 → 0.998 | 87.1% → 86.2% | 0.1% → 0.1% | 94.0% → 93.9% | 0.8% → 0.5% |
| adversarial humans: human | 3633 / 0 | – | – → – | 0.3% → 0.2% | – → – | 3.0% → 2.6% |
| in-domain test, 0-100 words | 124 / 1326 | 0.981 → 0.984 | 83.3% → 82.7% | 0.8% → 1.6% | 94.9% → 93.7% | 10.5% → 5.6% |
| in-domain test, 101-200 words | 1358 / 2543 | 0.993 → 0.993 | 87.9% → 87.7% | 0.4% → 0.4% | 95.1% → 94.5% | 3.0% → 2.1% |
| in-domain test, 201-300 words | 814 / 918 | 0.997 → 0.997 | 86.4% → 85.9% | 0.1% → 0.0% | 93.2% → 94.0% | 0.6% → 0.6% |
| in-domain test, >300 words | 5951 / 2895 | 0.999 → 1.000 | 89.8% → 92.6% | 0.0% → 0.0% | 96.0% → 96.6% | 0.1% → 0.1% |
| academic2: humans, original (pes2o_x + theses + acad2 originals, held out) | 2864 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.2% → 0.1% |
| academic2: AI: back-translated (pt/de) | 2864 / 171 | 0.994 → 0.998 | 74.9% → 87.1% | 0.0% → 0.0% | 86.5% → 93.6% | 0.2% → 0.1% |
| academic2: AI: paraphrase of AI text | 2864 / 216 | 0.999 → 1.000 | 85.6% → 92.1% | 0.0% → 0.0% | 92.6% → 97.2% | 0.2% → 0.1% |
| academic2: humans, lightly LLM-polished (label human) | 242 / 0 | – | – → – | 0.0% → 0.4% | – → – | 2.1% → 1.7% |
| academic2: AI: thorough LLM rewrite of a human paragraph | 2864 / 136 | 0.980 → 0.992 | 37.5% → 59.6% | 0.0% → 0.0% | 53.7% → 78.7% | 0.2% → 0.1% |
| academic2: AI sections from title/outline, held-out grok-4.3 | 2864 / 161 | 1.000 → 1.000 | 88.2% → 94.4% | 0.0% → 0.0% | 97.5% → 96.9% | 0.2% → 0.1% |
| academic2: AI sections from title/outline, seen generators | 2864 / 206 | 0.999 → 1.000 | 82.0% → 92.7% | 0.0% → 0.0% | 92.2% → 96.1% | 0.2% → 0.1% |
| held-out academic humans: acad2 | 84 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.0% → 1.2% |
| held-out academic humans: mage | 1024 / 0 | – | – → – | 0.4% → 0.6% | – → – | 3.1% → 1.9% |
| held-out academic humans: pes2o | 5303 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.1% → 0.0% |
| held-out academic humans: pes2o_x | 1820 / 0 | – | – → – | 0.0% → 0.1% | – → – | 0.2% → 0.1% |
| held-out academic humans: raid | 519 / 0 | – | – → – | 0.6% → 0.4% | – → – | 4.8% → 4.0% |
| held-out academic humans: theses_fr | 960 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.2% → 0.0% |

## 3. The price: non-academic human text

Our held-out sets (windows; `calibration-side` rows were part of 2026.12.3's threshold choice, so they are not a fair test of 2026.12.3):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| held-out drlx:news | 1459 | 0.3% → 0.1% | 4.5% → 3.1% |
| held-out drlx:novel | 1885 | 0.6% → 0.4% | 3.2% → 2.4% |
| held-out drlx:seo | 1001 | 7.6% → 6.1% | 16.1% → 12.9% |
| held-out drlx:webtext | 1006 | 12.5% → 9.2% | 33.7% → 28.8% |
| held-out drlx:wiki | 1215 | 0.1% → 0.1% | 1.6% → 1.2% |
| held-out new genres, all | 6566 | 3.4% → 2.5% | 9.8% → 8.0% |
| informal humans (test) | 467 | 0.4% → 0.0% | 1.9% → 0.2% |
| unseen-domain non-academic humans | 1209 | 3.6% → 1.2% | 8.9% → 3.3% |
| calibration-side drlx:news (used for 2026.12.3 thresholds) | 1470 | 0.4% → 0.3% | 3.9% → 2.8% |
| calibration-side drlx:novel (used for 2026.12.3 thresholds) | 1855 | 0.6% → 0.2% | 3.7% → 2.3% |
| calibration-side drlx:seo (used for 2026.12.3 thresholds) | 1075 | 9.1% → 7.7% | 18.0% → 15.7% |
| calibration-side drlx:webtext (used for 2026.12.3 thresholds) | 1021 | 14.1% → 11.2% | 35.8% → 29.7% |
| calibration-side drlx:wiki (used for 2026.12.3 thresholds) | 1305 | 0.2% → 0.0% | 1.5% → 1.0% |

Benchmarks, clean non-academic humans (texts):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|

## Notes

- DetectRL AI rows carry no genre; `pipeline.bench.detectrl_domain` recovers it from the files' block layout. The shuffled Varying_Length AI rows and the mixed human-attack files stay mostly unknown and are not in the arXiv subset (9413 DetectRL rows unknown in all).
- MAGE is not independent of the base ModernBERT (trained on MAGE).
- Leak exclusions: a text is kept only if it is clean under both runs' leak indexes (2026.12.3 index for the old run, the rebuilt index with the second fine-tune's windows for the new run) and scored in both. The new model was scored on the academic subsets only, so the benchmarks' non-academic humans are not measured.
- English only: windows that pipeline/lang.py finds not to be English (51 theses.fr windows in French) are left out of our held-out sets and of threshold choice.
- The thesis and the AI notes PDF were not read or scored.
