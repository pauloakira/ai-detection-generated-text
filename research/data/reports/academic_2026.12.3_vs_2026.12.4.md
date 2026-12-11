# Academic text: calibration 2026.12.3 → 2026.12.4

Thresholds (fused scale): 1 % point 0.9872 → 0.9855; 5 % point 0.9841 → 0.9566. Both verdicts are ModernBERT alone with the same weights and the same fusion map, so AUROC is identical and only the operating points move. Each cell is old → new. Benchmarks: independent view (run `offline-2026.12.3`, no model run). Human FPR on the benchmarks uses clean humans of the same subset.

## 1. Benchmarks, academic subsets

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| RAID abstracts | 517 / 20694 | 0.985 | 68.6% → 84.6% | 0.0% → 0.6% | 87.2% → 92.7% | 1.0% → 4.8% |
| DetectRL arXiv | 7522 / 6532 | 0.953 | 40.0% → 61.8% | 0.0% → 0.0% | 66.6% → 77.4% | 0.0% → 0.7% |
| MAGE SciGen (not independent) | 2524 / 2239 | 0.992 | 52.6% → 79.0% | 0.0% → 0.5% | 84.3% → 94.4% | 1.0% → 4.0% |
| MAGE PubMedQA, GPT-4 OOD (not independent) | 200 / 600 | 0.771 | 16.3% → 31.8% | 0.0% → 0.0% | 34.0% → 43.5% | 1.0% → 6.0% |

### RAID abstracts

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 517 / 1797 | 0.987 | 73.7% → 86.6% | 0.0% → 0.6% | 88.8% → 94.0% | 1.0% → 4.8% |
| article_deletion | 517 / 1605 | 0.971 | 65.6% → 80.0% | 0.0% → 0.6% | 81.9% → 87.9% | 1.0% → 4.8% |
| clean | 517 / 1696 | 0.990 | 75.5% → 88.9% | 0.0% → 0.6% | 91.2% → 95.2% | 1.0% → 4.8% |
| homoglyph | 517 / 1780 | 0.992 | 75.9% → 88.8% | 0.0% → 0.6% | 90.9% → 95.7% | 1.0% → 4.8% |
| insert_paragraphs | 517 / 1698 | 0.991 | 74.4% → 88.6% | 0.0% → 0.6% | 90.9% → 94.8% | 1.0% → 4.8% |
| number | 517 / 1673 | 0.990 | 74.5% → 87.7% | 0.0% → 0.6% | 90.3% → 94.6% | 1.0% → 4.8% |
| paraphrased | 517 / 1748 | 0.978 | 48.3% → 75.2% | 0.0% → 0.6% | 79.5% → 88.4% | 1.0% → 4.8% |
| perplexity_misspelling | 517 / 1725 | 0.986 | 73.1% → 85.9% | 0.0% → 0.6% | 87.6% → 92.8% | 1.0% → 4.8% |
| synonym | 517 / 1769 | 0.976 | 53.0% → 75.1% | 0.0% → 0.6% | 79.3% → 88.2% | 1.0% → 4.8% |
| upper_lower | 517 / 1749 | 0.981 | 58.5% → 82.1% | 0.0% → 0.6% | 85.2% → 90.7% | 1.0% → 4.8% |
| whitespace | 517 / 1797 | 0.991 | 75.5% → 88.3% | 0.0% → 0.6% | 90.3% → 95.3% | 1.0% → 4.8% |
| zero_width_space | 517 / 1657 | 0.991 | 75.7% → 88.6% | 0.0% → 0.6% | 90.8% → 94.8% | 1.0% → 4.8% |

Human text after an attack (should not be flagged):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| alternative_spelling | 273 | 0.0% → 0.4% | 0.7% → 4.4% |
| article_deletion | 276 | 0.0% → 0.0% | 0.0% → 0.7% |
| homoglyph | 285 | 0.0% → 0.7% | 1.1% → 5.6% |
| insert_paragraphs | 279 | 0.0% → 0.4% | 1.1% → 4.7% |
| number | 293 | 0.0% → 0.3% | 0.3% → 5.1% |
| paraphrase | 277 | 0.7% → 9.7% | 14.1% → 28.9% |
| perplexity_misspelling | 293 | 0.0% → 0.7% | 1.0% → 3.4% |
| synonym | 290 | 0.0% → 0.0% | 0.0% → 0.0% |
| upper_lower | 285 | 0.0% → 0.0% | 0.0% → 2.1% |
| whitespace | 287 | 0.0% → 0.0% | 0.3% → 4.5% |
| zero_width_space | 273 | 0.0% → 0.7% | 0.7% → 5.9% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 7 / 4515 | 0.991 | 64.7% → 84.9% | 0.0% → 0.0% | 88.0% → 94.0% | 0.0% → 0.0% |
| 101-200 | 377 / 9479 | 0.983 | 69.8% → 85.1% | 0.0% → 0.5% | 87.7% → 92.9% | 1.1% → 5.8% |
| >200 | 133 / 6700 | 0.989 | 69.6% → 83.8% | 0.0% → 0.8% | 86.1% → 91.6% | 0.8% → 2.3% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| chatgpt | 517 / 1208 | 0.999 | 86.9% → 96.9% | 0.0% → 0.6% | 98.2% → 99.3% | 1.0% → 4.8% |
| cohere | 517 / 1166 | 0.944 | 22.0% → 45.5% | 0.0% → 0.6% | 52.0% → 71.5% | 1.0% → 4.8% |
| cohere-chat | 517 / 1216 | 0.986 | 65.0% → 83.8% | 0.0% → 0.6% | 86.3% → 92.4% | 1.0% → 4.8% |
| gpt2 | 517 / 2453 | 0.986 | 62.7% → 82.0% | 0.0% → 0.6% | 85.4% → 92.0% | 1.0% → 4.8% |
| gpt3 | 517 / 1231 | 0.993 | 53.6% → 84.8% | 0.0% → 0.6% | 88.8% → 96.9% | 1.0% → 4.8% |
| gpt4 | 517 / 1194 | 0.976 | 56.3% → 75.6% | 0.0% → 0.6% | 79.1% → 87.7% | 1.0% → 4.8% |
| llama-chat | 517 / 2421 | 0.999 | 90.0% → 98.1% | 0.0% → 0.6% | 98.6% → 99.4% | 1.0% → 4.8% |
| mistral | 517 / 2509 | 0.969 | 54.9% → 74.7% | 0.0% → 0.6% | 78.3% → 85.3% | 1.0% → 4.8% |
| mistral-chat | 517 / 2454 | 0.997 | 82.2% → 94.8% | 0.0% → 0.6% | 96.1% → 98.8% | 1.0% → 4.8% |
| mpt | 517 / 2468 | 0.979 | 65.8% → 79.7% | 0.0% → 0.6% | 82.9% → 89.3% | 1.0% → 4.8% |
| mpt-chat | 517 / 2374 | 0.998 | 85.6% → 96.5% | 0.0% → 0.6% | 97.7% → 99.3% | 1.0% → 4.8% |

### DetectRL arXiv

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| LLM-polished | 7522 / 564 | 0.984 | 52.7% → 77.8% | 0.0% → 0.0% | 82.4% → 90.1% | 0.0% → 0.7% |
| back-translated | 7522 / 563 | 0.754 | 1.4% → 10.3% | 0.0% → 0.0% | 13.7% → 26.5% | 0.0% → 0.7% |
| character / word perturbation | 7522 / 1663 | 0.928 | 8.4% → 40.2% | 0.0% → 0.0% | 47.7% → 65.5% | 0.0% → 0.7% |
| clean | 7522 / 1985 | 0.994 | 62.6% → 81.9% | 0.0% → 0.0% | 86.6% → 92.5% | 0.0% → 0.7% |
| paraphrased (DIPPER) | 7522 / 556 | 0.993 | 55.8% → 78.1% | 0.0% → 0.0% | 80.6% → 89.2% | 0.0% → 0.7% |
| prompt attack | 7522 / 1201 | 0.980 | 51.3% → 67.7% | 0.0% → 0.0% | 70.4% → 81.7% | 0.0% → 0.7% |

Human text after an attack (should not be flagged):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| human, LLM-polished | 323 | 0.9% → 6.2% | 10.5% → 25.4% |
| human, back-translated | 335 | 0.0% → 0.0% | 0.0% → 0.0% |
| human, paraphrased (DIPPER) | 251 | 0.0% → 0.8% | 3.2% → 15.5% |
| human, perturbed | 993 | 0.0% → 0.0% | 0.0% → 0.0% |
| paraphrase_dipper_llm | 17 | 52.9% → 76.5% | 82.4% → 94.1% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 182 / 856 | 0.931 | 39.8% → 66.0% | 0.0% → 0.0% | 71.0% → 83.3% | 0.0% → 6.6% |
| 101-200 | 5481 / 4426 | 0.948 | 39.0% → 59.7% | 0.0% → 0.0% | 64.6% → 76.4% | 0.0% → 0.7% |
| >200 | 1859 / 1250 | 0.957 | 43.8% → 66.2% | 0.0% → 0.0% | 70.6% → 77.3% | 0.0% → 0.1% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| ChatGPT | 7522 / 1628 | 0.972 | 56.9% → 74.5% | 0.0% → 0.0% | 78.0% → 86.2% | 0.0% → 0.7% |
| Claude-instant | 7522 / 1632 | 0.876 | 4.8% → 26.7% | 0.0% → 0.0% | 33.4% → 48.5% | 0.0% → 0.7% |
| Google-PaLM | 7522 / 1648 | 0.975 | 39.0% → 65.3% | 0.0% → 0.0% | 70.6% → 82.6% | 0.0% → 0.7% |
| Llama-2-70b | 7522 / 1603 | 0.990 | 60.1% → 81.3% | 0.0% → 0.0% | 84.9% → 92.9% | 0.0% → 0.7% |

### MAGE SciGen (not independent)

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| clean | 2524 / 2239 | 0.992 | 52.6% → 79.0% | 0.0% → 0.5% | 84.3% → 94.4% | 1.0% → 4.0% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 321 / 784 | 0.962 | 28.4% → 62.1% | 0.0% → 1.6% | 71.2% → 90.6% | 2.5% → 13.4% |
| 101-200 | 1605 / 610 | 0.995 | 58.9% → 83.9% | 0.1% → 0.4% | 89.2% → 95.4% | 0.9% → 3.2% |
| >200 | 598 / 845 | 0.998 | 70.4% → 91.0% | 0.0% → 0.2% | 93.0% → 97.2% | 0.3% → 1.2% |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 13B | 2524 / 81 | 0.992 | 28.4% → 77.8% | 0.0% → 0.5% | 85.2% → 90.1% | 1.0% → 4.0% |
| 30B | 2524 / 92 | 0.982 | 25.0% → 65.2% | 0.0% → 0.5% | 73.9% → 89.1% | 1.0% → 4.0% |
| 65B | 2524 / 93 | 0.988 | 18.3% → 69.9% | 0.0% → 0.5% | 78.5% → 88.2% | 1.0% → 4.0% |
| 7B | 2524 / 89 | 0.993 | 36.0% → 79.8% | 0.0% → 0.5% | 85.4% → 95.5% | 1.0% → 4.0% |
| GLM130B | 2524 / 76 | 0.994 | 38.2% → 77.6% | 0.0% → 0.5% | 86.8% → 96.1% | 1.0% → 4.0% |
| bloom_7b | 2524 / 65 | 0.999 | 87.7% → 96.9% | 0.0% → 0.5% | 96.9% → 100.0% | 1.0% → 4.0% |
| flan_t5_base | 2524 / 93 | 0.989 | 22.6% → 64.5% | 0.0% → 0.5% | 72.0% → 93.5% | 1.0% → 4.0% |
| flan_t5_large | 2524 / 94 | 0.987 | 18.1% → 57.4% | 0.0% → 0.5% | 71.3% → 89.4% | 1.0% → 4.0% |
| flan_t5_small | 2524 / 93 | 0.986 | 25.8% → 57.0% | 0.0% → 0.5% | 65.6% → 88.2% | 1.0% → 4.0% |
| flan_t5_xl | 2524 / 86 | 0.978 | 17.4% → 51.2% | 0.0% → 0.5% | 62.8% → 83.7% | 1.0% → 4.0% |
| flan_t5_xxl | 2524 / 94 | 0.996 | 42.6% → 79.8% | 0.0% → 0.5% | 86.2% → 96.8% | 1.0% → 4.0% |
| gpt-3.5-trubo | 2524 / 95 | 0.999 | 84.2% → 94.7% | 0.0% → 0.5% | 96.8% → 98.9% | 1.0% → 4.0% |
| gpt_j | 2524 / 54 | 0.999 | 88.9% → 94.4% | 0.0% → 0.5% | 98.1% → 100.0% | 1.0% → 4.0% |
| gpt_neox | 2524 / 36 | 0.999 | 83.3% → 88.9% | 0.0% → 0.5% | 94.4% → 100.0% | 1.0% → 4.0% |
| opt_1.3b | 2524 / 85 | 0.995 | 75.3% → 89.4% | 0.0% → 0.5% | 91.8% → 96.5% | 1.0% → 4.0% |
| opt_125m | 2524 / 78 | 0.973 | 44.9% → 66.7% | 0.0% → 0.5% | 67.9% → 84.6% | 1.0% → 4.0% |
| opt_13b | 2524 / 75 | 0.999 | 90.7% → 94.7% | 0.0% → 0.5% | 94.7% → 98.7% | 1.0% → 4.0% |
| opt_2.7b | 2524 / 86 | 0.999 | 91.9% → 96.5% | 0.0% → 0.5% | 97.7% → 98.8% | 1.0% → 4.0% |
| opt_30b | 2524 / 86 | 1.000 | 97.7% → 98.8% | 0.0% → 0.5% | 98.8% → 100.0% | 1.0% → 4.0% |
| opt_350m | 2524 / 83 | 0.998 | 83.1% → 90.4% | 0.0% → 0.5% | 97.6% → 98.8% | 1.0% → 4.0% |
| opt_6.7b | 2524 / 85 | 0.995 | 69.4% → 83.5% | 0.0% → 0.5% | 89.4% → 96.5% | 1.0% → 4.0% |
| opt_iml_30b | 2524 / 87 | 0.996 | 78.2% → 88.5% | 0.0% → 0.5% | 88.5% → 96.6% | 1.0% → 4.0% |
| opt_iml_max_1.3b | 2524 / 94 | 0.992 | 54.3% → 80.9% | 0.0% → 0.5% | 84.0% → 90.4% | 1.0% → 4.0% |
| t0_11b | 2524 / 94 | 0.993 | 37.2% → 71.3% | 0.0% → 0.5% | 73.4% → 95.7% | 1.0% → 4.0% |
| t0_3b | 2524 / 94 | 0.993 | 28.7% → 70.2% | 0.0% → 0.5% | 79.8% → 95.7% | 1.0% → 4.0% |
| text-davinci-002 | 2524 / 59 | 0.989 | 32.2% → 69.5% | 0.0% → 0.5% | 79.7% → 93.2% | 1.0% → 4.0% |
| text-davinci-003 | 2524 / 92 | 0.999 | 68.5% → 95.7% | 0.0% → 0.5% | 96.7% → 100.0% | 1.0% → 4.0% |

### MAGE PubMedQA, GPT-4 OOD (not independent)

AI side, by attack (against the subset's clean humans):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| clean | 200 / 200 | 0.980 | 42.5% → 75.5% | 0.0% → 0.0% | 78.5% → 89.5% | 1.0% → 6.0% |
| paraphrased (GPT-3.5) | 200 / 400 | 0.667 | 3.2% → 10.0% | 0.0% → 0.0% | 11.8% → 20.5% | 1.0% → 6.0% |

By length (words; AI and clean humans of the same band):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| 0-100 | 3 / 74 | 1.000 | 25.7% → 52.7% | 0.0% → 0.0% | 56.8% → 70.3% | 0.0% → 0.0% |
| 101-200 | 197 / 361 | 0.703 | 12.7% → 24.7% | 0.0% → 0.0% | 26.9% → 34.1% | 1.0% → 6.1% |
| >200 | 0 / 165 | – | 20.0% → 38.2% | – → – | 39.4% → 52.1% | – → – |

By generator (AI rows ≥ 30):

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| gpt4 | 200 / 200 | 0.980 | 42.5% → 75.5% | 0.0% → 0.0% | 78.5% → 89.5% | 1.0% → 6.0% |
| gpt4_para | 200 / 200 | 0.807 | 6.5% → 18.5% | 0.0% → 0.0% | 21.0% → 35.5% | 1.0% → 6.0% |
| human_para | 200 / 200 | 0.526 | 0.0% → 1.5% | 0.0% → 0.0% | 2.5% → 5.5% | 1.0% → 6.0% |

## 2. Our academic held-out sets (windows)

| set | humans / AI | AUROC | TPR @1% | human FPR @1% | TPR @5% | human FPR @5% |
|---|---|---|---|---|---|---|
| in-domain test (academic) | 6422 / 7476 | 0.998 | 72.5% → 87.8% | 0.0% → 0.1% | 90.2% → 95.3% | 0.2% → 0.9% |
| unseen domain (academic, held-out half) | 1384 / 1124 | 1.000 | 75.0% → 90.8% | 0.0% → 0.0% | 93.0% → 96.4% | 0.0% → 0.1% |
| unseen generator (academic) | 6422 / 5438 | 0.998 | 75.3% → 91.1% | 0.0% → 0.1% | 93.0% → 96.2% | 0.2% → 0.9% |
| adversarial (academic), all | 6422 / 10431 | 0.983 | 60.3% → 76.6% | 0.0% → 0.1% | 79.1% → 85.5% | 0.2% → 0.9% |
| adversarial: article_deletion | 6422 / 1034 | 0.993 | 61.7% → 79.2% | 0.0% → 0.1% | 80.8% → 87.0% | 0.2% → 0.9% |
| adversarial: homoglyph | 6422 / 1051 | 0.997 | 73.5% → 87.2% | 0.0% → 0.1% | 89.4% → 94.1% | 0.2% → 0.9% |
| adversarial: llm_polishing | 6422 / 1034 | 1.000 | 89.5% → 97.2% | 0.0% → 0.1% | 97.8% → 99.6% | 0.2% → 0.9% |
| adversarial: paraphrase | 6422 / 1025 | 0.994 | 47.3% → 74.1% | 0.0% → 0.1% | 78.0% → 88.7% | 0.2% → 0.9% |
| adversarial: paraphrase_decoder | 6422 / 1000 | 0.861 | 5.0% → 11.2% | 0.0% → 0.1% | 14.7% → 24.6% | 0.2% → 0.9% |
| adversarial: perplexity_misspelling | 6422 / 1058 | 0.997 | 71.3% → 85.3% | 0.0% → 0.1% | 87.8% → 93.6% | 0.2% → 0.9% |
| adversarial: synonym | 6422 / 1056 | 0.993 | 48.0% → 73.5% | 0.0% → 0.1% | 77.3% → 86.7% | 0.2% → 0.9% |
| adversarial: upper_lower | 6422 / 1063 | 0.995 | 57.4% → 82.5% | 0.0% → 0.1% | 85.1% → 90.2% | 0.2% → 0.9% |
| adversarial: whitespace | 6422 / 1055 | 0.997 | 72.5% → 85.6% | 0.0% → 0.1% | 88.1% → 93.4% | 0.2% → 0.9% |
| adversarial: zero_width_space | 6422 / 1055 | 0.997 | 73.9% → 87.1% | 0.0% → 0.1% | 89.0% → 94.0% | 0.2% → 0.9% |
| adversarial humans: human | 3633 / 0 | – | – → – | 0.0% → 0.3% | – → – | 0.6% → 3.0% |
| in-domain test, 0-100 words | 124 / 1303 | 0.981 | 63.2% → 83.3% | 0.0% → 0.8% | 86.6% → 94.9% | 1.6% → 10.5% |
| in-domain test, 101-200 words | 1310 / 2517 | 0.993 | 73.6% → 87.8% | 0.0% → 0.4% | 90.2% → 95.1% | 0.7% → 3.1% |
| in-domain test, 201-300 words | 781 / 898 | 0.997 | 73.5% → 86.2% | 0.0% → 0.1% | 88.5% → 93.2% | 0.3% → 0.6% |
| in-domain test, >300 words | 4207 / 2758 | 0.999 | 75.6% → 90.4% | 0.0% → 0.0% | 92.5% → 96.3% | 0.0% → 0.0% |
| held-out academic humans: mage | 1024 / 0 | – | – → – | 0.0% → 0.4% | – → – | 0.8% → 3.1% |
| held-out academic humans: pes2o | 5303 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.0% → 0.1% |
| held-out academic humans: raid | 519 / 0 | – | – → – | 0.0% → 0.6% | – → – | 1.0% → 4.8% |
| held-out academic humans: theses_fr | 960 / 0 | – | – → – | 0.0% → 0.0% | – → – | 0.0% → 0.2% |

## 3. The price: non-academic human text

Our held-out sets (windows; `calibration-side` rows were part of 2026.12.3's threshold choice, so they are not a fair test of 2026.12.3):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| held-out drlx:news | 1459 | 0.1% → 0.3% | 1.0% → 4.5% |
| held-out drlx:novel | 1885 | 0.1% → 0.6% | 1.1% → 3.2% |
| held-out drlx:seo | 1001 | 3.0% → 7.6% | 9.1% → 16.1% |
| held-out drlx:webtext | 1006 | 1.9% → 12.5% | 17.9% → 33.7% |
| held-out drlx:wiki | 1215 | 0.1% → 0.1% | 0.6% → 1.6% |
| held-out new genres, all | 6566 | 0.8% → 3.4% | 4.8% → 9.8% |
| informal humans (test) | 467 | 0.0% → 0.4% | 0.6% → 1.9% |
| unseen-domain non-academic humans | 1209 | 0.8% → 3.6% | 4.1% → 8.9% |
| calibration-side drlx:news (used for 2026.12.3 thresholds) | 1470 | 0.0% → 0.4% | 1.0% → 3.9% |
| calibration-side drlx:novel (used for 2026.12.3 thresholds) | 1855 | 0.0% → 0.6% | 1.0% → 3.7% |
| calibration-side drlx:seo (used for 2026.12.3 thresholds) | 1075 | 4.4% → 9.1% | 10.9% → 18.0% |
| calibration-side drlx:webtext (used for 2026.12.3 thresholds) | 1021 | 2.0% → 14.1% | 18.0% → 35.8% |
| calibration-side drlx:wiki (used for 2026.12.3 thresholds) | 1305 | 0.0% → 0.2% | 0.2% → 1.5% |

Benchmarks, clean non-academic humans (texts):

| set | humans | FPR @1% point | FPR @5% point |
|---|---|---|---|
| raid_slice:books | 1779 | 0.0% → 0.0% | 0.0% → 0.4% |
| raid_slice:news | 1778 | 0.0% → 0.0% | 0.0% → 0.2% |
| raid_slice:poetry | 1770 | 0.1% → 0.8% | 1.1% → 2.1% |
| detectrl:writing_prompt | 11755 | 0.0% → 0.1% | 0.2% → 0.7% |
| detectrl:xsum | 7190 | 0.0% → 0.0% | 0.0% → 0.2% |
| detectrl:yelp_review | 7724 | 0.0% → 0.0% | 0.0% → 0.1% |
| mage:cmv | 2354 | 0.0% → 0.0% | 0.0% → 0.3% |
| mage:cnn | 200 | 0.0% → 0.0% | 0.0% → 0.5% |
| mage:dialogsum | 162 | 0.6% → 8.6% | 13.0% → 28.4% |
| mage:eli5 | 3154 | 0.0% → 0.2% | 0.5% → 1.9% |
| mage:hswag | 3272 | 0.2% → 2.0% | 3.2% → 11.7% |
| mage:imdb | 200 | 0.0% → 0.0% | 0.5% → 0.5% |
| mage:roct | 3275 | 0.0% → 0.1% | 0.3% → 1.7% |
| mage:squad | 2428 | 0.0% → 0.6% | 0.8% → 2.9% |
| mage:tldr | 2533 | 0.3% → 1.9% | 3.2% → 10.6% |
| mage:wp | 3099 | 0.0% → 0.1% | 0.1% → 0.4% |
| mage:xsum | 3218 | 0.0% → 0.1% | 0.2% → 0.5% |
| mage:yelp | 2652 | 0.0% → 0.1% | 0.1% → 0.3% |

## Notes

- DetectRL AI rows carry no genre; `pipeline.bench.detectrl_domain` recovers it from the files' block layout. The shuffled Varying_Length AI rows and the mixed human-attack files stay mostly unknown and are not in the arXiv subset (9413 DetectRL rows unknown in all).
- MAGE is not independent of the base ModernBERT (trained on MAGE).
- Leak exclusions use the 2026.12.3 leak index (train, calib, calib_ood, calib_x).
- English only: windows that pipeline/lang.py finds not to be English (51 theses.fr windows in French) are left out of our held-out sets and of threshold choice.
- The thesis and the AI notes PDF were not read or scored.
