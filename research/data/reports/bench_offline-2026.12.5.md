# Benchmark results: calibration 2026.12.5

Run `offline-2026.12.5` (offline re-score (ModernBERT logits from pipeline.bench.logits, no model run)), 2026-12-11T01:55:57+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 242 exact-or-near of 84676 texts; by split {'train': 108, 'adversarial': 53, 'calib': 35, 'test': 20, 'unseen_gen': 7, 'unseen_domain': 7, 'calib_x': 5, 'calib_ood': 4, 'test_x': 3}; 152 excluded from `independent`.


### independent (8023 AI, 7522 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.948 | 0.889 | 80.8% | 87.2% | – |
| p_modernbert | 0.948 | 0.889 | 80.8% | 87.2% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.4% | 48.5% | – |

Fused at **our** thresholds: 1 % → TPR 60.8%, human FPR 0.0% (attacked humans 4.9%); 5 % → TPR 76.4%, human FPR 0.2% (attacked 9.5%), F1 0.854.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 21 / 0 | 0.921 | – / 0.921 / – | 57.1% / 81.0% | 23.8% / 42.9% | – / – |
| ChatGPT | 1910 / 0 | 0.968 | – / 0.968 / – | 88.5% / 92.6% | 70.6% / 85.8% | – / – |
| Claude-instant | 1957 / 0 | 0.895 | – / 0.895 / – | 57.4% / 69.5% | 31.8% / 49.9% | – / – |
| Google-PaLM | 2221 / 0 | 0.973 | – / 0.973 / – | 84.7% / 90.8% | 65.5% / 81.0% | – / – |
| Llama-2-70b | 1914 / 0 | 0.985 | – / 0.985 / – | 92.6% / 95.9% | 75.4% / 89.2% | – / – |
| human | 0 / 9484 | – | – / – / – | – / – | – / – | 1.0% / 2.1% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 6989 / 1962 | 0.959 | – / 0.959 / – | 81.6% / 88.0% | 61.9% / 77.6% | 4.9% / 9.5% |
| arxiv | 999 / 7522 | 0.931 | – / 0.931 / – | 74.5% / 81.7% | 51.4% / 67.5% | 0.0% / 0.2% |
| writing_prompt | 20 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| xsum | 10 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| yelp_review | 5 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 321 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 599 / 0 | 0.959 | – / 0.959 / – | 68.4% / 81.1% | 28.0% / 59.9% | – / – |
| adversarial_character_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 556 / 0 | 0.961 | – / 0.961 / – | 73.4% / 83.3% | 38.5% / 64.6% | – / – |
| adversarial_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 581 / 0 | 0.907 | – / 0.907 / – | 58.7% / 70.7% | 26.0% / 49.4% | – / – |
| none | 3123 / 7522 | 0.990 | – / 0.990 / – | 92.3% / 95.7% | 77.7% / 90.6% | 0.0% / 0.2% |
| paraphrase_back_translation_human | 0 / 335 | – | – / – / – | – / – | – / – | 0.0% / 0.6% |
| paraphrase_back_translation_llm | 563 / 0 | 0.671 | – / 0.671 / – | 23.1% / 35.3% | 2.8% / 15.6% | – / – |
| paraphrase_dipper_human | 0 / 251 | – | – / – / – | – / – | – / – | 2.0% / 13.5% |
| paraphrase_dipper_llm | 556 / 17 | 0.994 | – / 0.994 / – | 91.5% / 95.9% | 77.3% / 87.6% | 70.6% / 82.4% |
| paraphrase_polish_human | 0 / 366 | – | – / – / – | – / – | – / – | 21.6% / 37.2% |
| paraphrase_polish_llm | 610 / 0 | 0.985 | – / 0.985 / – | 90.0% / 94.8% | 71.1% / 84.9% | – / – |
| prompt_SICO | 670 / 0 | 0.995 | – / 0.995 / – | 94.6% / 97.0% | 81.6% / 92.2% | – / – |
| prompt_few_shot | 765 / 0 | 0.970 | – / 0.970 / – | 80.7% / 90.2% | 63.7% / 76.3% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 1227 / 279 | 0.926 | – / 0.926 / – | 84.9% / 90.6% | 68.7% / 81.7% | 12.2% / 18.6% |
| 101-200 | 5269 / 6857 | 0.952 | – / 0.952 / – | 80.3% / 86.8% | 61.4% / 75.5% | 0.8% / 2.0% |
| 201-300 | 1479 / 2327 | 0.957 | – / 0.957 / – | 80.0% / 87.1% | 52.6% / 76.1% | 0.3% / 0.6% |
| 301-400 | 48 / 20 | 0.868 | – / 0.868 / – | 54.2% / 56.2% | 35.4% / 47.9% | 0.0% / 0.0% |
| >400 | 0 / 1 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 241 / 756 | 0.972 | – / 0.972 / – | 80.9% / 87.6% | 56.0% / 75.9% | 0.0% / 0.3% |
| Data_Mixing/llm_centered_mixing | 1 / 252 | 0.909 | – / 0.909 / – | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Data_Mixing/multi_llm_mixing | 48 / 252 | 0.997 | – / 0.997 / – | 93.8% / 97.9% | 81.2% / 93.8% | 0.0% / 0.0% |
| Data_Mixing_Human/data_mixing_attacks | 296 / 503 | 0.992 | – / 0.992 / – | 92.6% / 95.9% | 78.0% / 91.2% | 0.0% / 0.4% |
| Data_Mixing_Human/human_centered_mixing | 250 / 251 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.6% / 90.8% | 0.0% / 0.8% |
| Data_Mixing_Human/multi_human_mixing | 48 / 252 | 0.997 | – / 0.997 / – | 93.8% / 97.9% | 81.2% / 93.8% | 0.0% / 0.0% |
| Direct_Prompt/direct_prompt | 251 / 252 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_arxiv | 999 / 999 | 0.931 | – / 0.931 / – | 74.5% / 81.7% | 51.4% / 67.5% | 0.0% / 0.1% |
| Multi_Domain/multi_domains_writing_prompt | 20 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_xsum | 10 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_yelp_review | 5 / 0 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_LLM/multi_llms_ChatGPT | 250 / 250 | 0.959 | – / 0.959 / – | 82.8% / 89.2% | 64.8% / 80.0% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Claude-instant | 252 / 250 | 0.878 | – / 0.878 / – | 45.2% / 60.7% | 24.2% / 37.7% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Google-PaLM | 283 / 250 | 0.964 | – / 0.964 / – | 77.7% / 86.2% | 57.2% / 73.1% | 0.0% / 0.8% |
| Multi_LLM/multi_llms_Llama-2-70b | 246 / 250 | 0.980 | – / 0.980 / – | 89.0% / 94.3% | 69.5% / 85.4% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 252 / 252 | 0.881 | – / 0.881 / – | 69.4% / 76.6% | 48.0% / 63.5% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 251 / 252 | 0.658 | – / 0.658 / – | 23.5% / 35.9% | 4.0% / 15.9% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 250 / 252 | 0.995 | – / 0.995 / – | 91.6% / 96.8% | 77.2% / 87.2% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_polish_llm | 255 / 252 | 0.981 | – / 0.981 / – | 91.0% / 94.5% | 72.2% / 85.9% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 225 / 193 | 0.990 | – / 0.990 / – | 92.4% / 96.4% | 78.2% / 90.7% | 16.1% / 23.8% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 251 / 251 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 0.0% / 0.4% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 251 / 251 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 2.0% / 13.5% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 251 / 274 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 21.9% / 38.3% |
| Perturbation_Attacks/perturbation_attacks_llm | 248 / 252 | 0.942 | – / 0.942 / – | 69.8% / 80.2% | 32.7% / 59.7% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_character_llm | 249 / 252 | 0.962 | – / 0.962 / – | 68.7% / 81.9% | 27.3% / 60.6% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_sent_llm | 246 / 252 | 0.960 | – / 0.960 / – | 74.8% / 85.0% | 36.2% / 67.1% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_word_llm | 250 / 252 | 0.920 | – / 0.920 / – | 60.4% / 72.4% | 24.0% / 50.4% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 225 / 237 | 0.990 | – / 0.990 / – | 92.4% / 96.4% | 78.2% / 90.7% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 251 / 252 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 251 / 252 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 251 / 252 | 0.991 | – / 0.991 / – | 92.4% / 95.6% | 77.7% / 90.8% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 261 / 252 | 0.994 | – / 0.994 / – | 94.6% / 96.6% | 82.0% / 92.3% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_attacks_llm | 285 / 252 | 0.980 | – / 0.980 / – | 86.0% / 92.3% | 71.2% / 83.2% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_few_shot_llm | 299 / 252 | 0.958 | – / 0.958 / – | 77.9% / 87.6% | 62.5% / 73.9% | 0.0% / 0.0% |
| Varying_Length/cross_length_100 | 2 / 28 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 50.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_120 | 2 / 21 | 0.378 | – / 0.378 / – | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 1 / 18 | 0.993 | – / 0.993 / – | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_160 | 3 / 17 | 0.971 | – / 0.971 / – | 0.0% / 66.7% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_180 | 1 / 13 | 0.994 | – / 0.994 / – | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 1 / 16 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 0.0% / 100.0% | 0.0% / 18.8% |
| Varying_Length/cross_length_200 | 0 / 8 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 1 / 3 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 2 / 3 | 0.994 | – / 0.994 / – | 50.0% / 100.0% | 50.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_260 | 0 / 1 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 0 / 2 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 0 / 35 | – | – / – / – | – / – | – / – | 0.0% / 14.3% |
| Varying_Length/cross_length_60 | 2 / 38 | 0.990 | – / 0.990 / – | 50.0% / 100.0% | 0.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_80 | 6 / 30 | 0.954 | – / 0.954 / – | 66.7% / 83.3% | 33.3% / 50.0% | 0.0% / 0.0% |

### all (8122 AI, 7525 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.948 | 0.890 | 81.0% | 87.4% | – |
| p_modernbert | 0.948 | 0.890 | 81.0% | 87.4% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.3% | 48.4% | – |

Fused at **our** thresholds: 1 % → TPR 61.0%, human FPR 0.0% (attacked humans 4.9%); 5 % → TPR 76.6%, human FPR 0.2% (attacked 9.5%), F1 0.855.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 6936 exact, 7627 exact-or-near of 59981 texts; by split {'test': 3614, 'adversarial': 1590, 'unseen_gen': 1536, 'unseen_domain': 639, 'calib_ood': 163, 'train': 68, 'calib': 11, 'calib_x': 5, 'test_x': 1}; 247 excluded from `independent`.


### independent (2839 AI, 2724 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.947 | 0.896 | 72.4% | 84.6% | – |
| p_modernbert | 0.947 | 0.896 | 72.5% | 84.6% | – |
| p_heuristic_baseline | 0.480 | 0.676 | 5.0% | 12.3% | – |

Fused at **our** thresholds: 1 % → TPR 63.6%, human FPR 0.3% (attacked humans –); 5 % → TPR 80.5%, human FPR 2.8% (attacked –), F1 0.879.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 81 / 0 | 0.985 | – / 0.985 / – | 77.8% / 91.4% | 71.6% / 86.4% | – / – |
| 30B | 92 / 0 | 0.980 | – / 0.980 / – | 71.7% / 88.0% | 59.8% / 82.6% | – / – |
| 65B | 93 / 0 | 0.985 | – / 0.985 / – | 78.5% / 92.5% | 61.3% / 87.1% | – / – |
| 7B | 89 / 0 | 0.992 | – / 0.992 / – | 82.0% / 94.4% | 70.8% / 89.9% | – / – |
| GLM130B | 76 / 0 | 0.992 | – / 0.992 / – | 88.2% / 96.1% | 77.6% / 94.7% | – / – |
| bloom_7b | 65 / 0 | 0.999 | – / 0.999 / – | 95.4% / 100.0% | 93.8% / 100.0% | – / – |
| flan_t5_base | 93 / 0 | 0.991 | – / 0.991 / – | 75.3% / 96.8% | 58.1% / 89.2% | – / – |
| flan_t5_large | 94 / 0 | 0.986 | – / 0.986 / – | 67.0% / 92.6% | 46.8% / 85.1% | – / – |
| flan_t5_small | 93 / 0 | 0.987 | – / 0.987 / – | 63.4% / 94.6% | 49.5% / 87.1% | – / – |
| flan_t5_xl | 86 / 0 | 0.979 | – / 0.979 / – | 64.0% / 90.7% | 40.7% / 80.2% | – / – |
| flan_t5_xxl | 94 / 0 | 0.996 | – / 0.996 / – | 91.5% / 100.0% | 76.6% / 97.9% | – / – |
| gpt-3.5-trubo | 95 / 0 | 0.997 | – / 0.997 / – | 94.7% / 96.8% | 90.5% / 96.8% | – / – |
| gpt4 | 200 / 0 | 0.973 | – / 0.973 / – | 74.5% / 87.0% | 66.0% / 84.0% | – / – |
| gpt4_para | 200 / 0 | 0.783 | – / 0.782 / – | 20.0% / 34.5% | 13.0% / 27.5% | – / – |
| gpt_j | 54 / 0 | 0.998 | – / 0.998 / – | 96.3% / 98.1% | 94.4% / 98.1% | – / – |
| gpt_neox | 36 / 0 | 0.998 | – / 0.998 / – | 91.7% / 100.0% | 86.1% / 97.2% | – / – |
| human | 0 / 2724 | – | – / – / – | – / – | – / – | 0.3% / 2.8% |
| human_para | 200 / 0 | 0.594 | – / 0.594 / – | 2.5% / 9.5% | 0.5% / 6.5% | – / – |
| opt_1.3b | 85 / 0 | 0.992 | – / 0.992 / – | 90.6% / 96.5% | 82.4% / 92.9% | – / – |
| opt_125m | 78 / 0 | 0.975 | – / 0.975 / – | 67.9% / 83.3% | 57.7% / 76.9% | – / – |
| opt_13b | 75 / 0 | 0.998 | – / 0.998 / – | 94.7% / 100.0% | 93.3% / 97.3% | – / – |
| opt_2.7b | 86 / 0 | 0.998 | – / 0.998 / – | 96.5% / 98.8% | 96.5% / 96.5% | – / – |
| opt_30b | 86 / 0 | 1.000 | – / 1.000 / – | 98.8% / 100.0% | 98.8% / 100.0% | – / – |
| opt_350m | 83 / 0 | 0.998 | – / 0.998 / – | 91.6% / 100.0% | 88.0% / 97.6% | – / – |
| opt_6.7b | 85 / 0 | 0.994 | – / 0.994 / – | 85.9% / 96.5% | 81.2% / 94.1% | – / – |
| opt_iml_30b | 87 / 0 | 0.995 | – / 0.995 / – | 88.5% / 97.7% | 86.2% / 95.4% | – / – |
| opt_iml_max_1.3b | 94 / 0 | 0.987 | – / 0.988 / – | 79.8% / 91.5% | 69.1% / 87.2% | – / – |
| t0_11b | 94 / 0 | 0.990 | – / 0.990 / – | 75.5% / 96.8% | 62.8% / 92.6% | – / – |
| t0_3b | 94 / 0 | 0.992 | – / 0.992 / – | 77.7% / 96.8% | 60.6% / 90.4% | – / – |
| text-davinci-002 | 59 / 0 | 0.984 | – / 0.984 / – | 81.4% / 93.2% | 71.2% / 86.4% | – / – |
| text-davinci-003 | 92 / 0 | 0.998 | – / 0.998 / – | 95.7% / 100.0% | 89.1% / 98.9% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| pubmed | 600 / 200 | 0.759 | – / 0.759 / – | 32.3% / 43.7% | 26.5% / 39.3% | 1.0% / 7.0% |
| sci_gen | 2239 / 2524 | 0.992 | – / 0.992 / – | 83.2% / 95.5% | 73.6% / 91.6% | 0.3% / 2.5% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 2439 / 2724 | 0.990 | – / 0.990 / – | 82.5% / 94.8% | 72.9% / 90.9% | 0.3% / 2.8% |
| paraphrase_gpt35 | 400 / 0 | 0.689 | – / 0.688 / – | 11.2% / 22.0% | 6.8% / 17.0% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 858 / 324 | 0.956 | – / 0.956 / – | 68.2% / 91.4% | 52.6% / 84.0% | 0.9% / 7.1% |
| 101-200 | 971 / 1802 | 0.897 | – / 0.897 / – | 64.7% / 73.4% | 57.4% / 70.4% | 0.3% / 2.8% |
| 201-300 | 393 / 545 | 0.961 | – / 0.961 / – | 77.4% / 83.7% | 72.0% / 81.4% | 0.0% / 0.4% |
| 301-400 | 156 / 44 | 0.970 | – / 0.970 / – | 82.1% / 87.2% | 79.5% / 85.9% | 0.0% / 2.3% |
| >400 | 461 / 9 | 0.988 | – / 0.988 / – | 89.2% / 95.2% | 84.8% / 92.6% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 200 | – | – / – / – | – / – | – / – | 1.0% / 7.0% |
| ood_gpt4: | 200 / 0 | 0.973 | – / 0.973 / – | 74.5% / 87.0% | 66.0% / 84.0% | – / – |
| ood_gpt4_para: | 400 / 0 | 0.689 | – / 0.688 / – | 11.2% / 22.0% | 6.8% / 17.0% | – / – |
| test | 0 / 2524 | – | – / – / – | – / – | – / – | 0.3% / 2.5% |
| test:continuation | 2239 / 0 | 0.991 | – / 0.991 / – | 83.2% / 95.5% | 73.6% / 91.6% | – / – |

### all (2848 AI, 2738 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.947 | 0.896 | 72.5% | 84.6% | – |
| p_modernbert | 0.947 | 0.896 | 72.5% | 84.6% | – |
| p_heuristic_baseline | 0.480 | 0.675 | 5.0% | 12.2% | – |

Fused at **our** thresholds: 1 % → TPR 63.7%, human FPR 0.3% (attacked humans –); 5 % → TPR 80.5%, human FPR 2.8% (attacked –), F1 0.879.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 8804 exact, 10767 exact-or-near of 99999 texts; by split {'test': 6572, 'adversarial': 3015, 'unseen_gen': 916, 'train': 156, 'calib': 85, 'calib_x': 14, 'unseen_domain': 5, 'calib_ood': 4}; 259 excluded from `independent`.


### independent (20694 AI, 517 clean human, 3111 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.980 | 0.968 | 86.1% | 91.9% | 86.1% / 91.9% |
| p_modernbert | 0.980 | 0.968 | 86.1% | 91.9% | 86.1% / 91.9% |
| p_heuristic_baseline | 0.661 | 0.919 | 12.7% | 24.0% | 12.7% / 24.0% |

Fused at **our** thresholds: 1 % → TPR 82.7%, human FPR 0.4% (attacked humans 1.2%); 5 % → TPR 91.6%, human FPR 4.1% (attacked 5.2%), F1 0.952.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| chatgpt | 1208 / 0 | 0.997 | – / 0.997 / – | 96.9% / 98.7% | 95.6% / 98.6% | – / – |
| cohere | 1166 / 0 | 0.938 | – / 0.938 / – | 52.2% / 70.0% | 45.5% / 69.2% | – / – |
| cohere-chat | 1216 / 0 | 0.983 | – / 0.983 / – | 85.0% / 91.5% | 82.2% / 91.3% | – / – |
| gpt2 | 2453 / 0 | 0.979 | – / 0.979 / – | 82.7% / 90.2% | 78.6% / 89.8% | – / – |
| gpt3 | 1231 / 0 | 0.991 | – / 0.991 / – | 88.1% / 96.2% | 82.6% / 95.7% | – / – |
| gpt4 | 1194 / 0 | 0.963 | – / 0.963 / – | 76.0% / 84.2% | 71.9% / 83.3% | – / – |
| human | 0 / 3628 | – | – / – / – | – / – | – / – | 1.1% / 5.0% |
| llama-chat | 2421 / 0 | 0.998 | – / 0.998 / – | 98.1% / 99.1% | 97.1% / 99.1% | – / – |
| mistral | 2509 / 0 | 0.968 | – / 0.968 / – | 79.2% / 86.2% | 73.7% / 86.0% | – / – |
| mistral-chat | 2454 / 0 | 0.995 | – / 0.995 / – | 94.3% / 97.7% | 92.4% / 97.6% | – / – |
| mpt | 2468 / 0 | 0.973 | – / 0.973 / – | 81.3% / 88.8% | 77.4% / 88.2% | – / – |
| mpt-chat | 2374 / 0 | 0.997 | – / 0.997 / – | 96.7% / 98.7% | 95.1% / 98.6% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 20694 / 3628 | 0.982 | – / 0.982 / – | 86.1% / 91.9% | 82.7% / 91.6% | 1.1% / 5.0% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 1797 / 273 | 0.985 | – / 0.985 / – | 87.8% / 93.7% | 85.6% / 93.4% | 0.4% / 2.9% |
| article_deletion | 1605 / 276 | 0.966 | – / 0.966 / – | 81.0% / 86.7% | 77.5% / 86.4% | 0.0% / 0.4% |
| homoglyph | 1780 / 285 | 0.991 | – / 0.991 / – | 90.7% / 95.2% | 88.0% / 95.1% | 0.7% / 4.9% |
| insert_paragraphs | 1698 / 279 | 0.989 | – / 0.989 / – | 90.2% / 94.6% | 86.7% / 94.5% | 0.0% / 3.6% |
| none | 1696 / 517 | 0.988 | – / 0.988 / – | 90.3% / 94.9% | 88.1% / 94.8% | 0.4% / 4.1% |
| number | 1673 / 293 | 0.987 | – / 0.987 / – | 89.1% / 94.5% | 86.8% / 94.1% | 0.3% / 4.1% |
| paraphrase | 1748 / 277 | 0.970 | – / 0.970 / – | 75.6% / 85.5% | 70.1% / 85.0% | 10.8% / 29.6% |
| perplexity_misspelling | 1725 / 293 | 0.984 | – / 0.984 / – | 87.3% / 92.4% | 84.3% / 91.9% | 0.3% / 2.4% |
| synonym | 1769 / 290 | 0.970 | – / 0.970 / – | 76.8% / 85.8% | 71.8% / 85.1% | 0.0% / 0.3% |
| upper_lower | 1749 / 285 | 0.977 | – / 0.977 / – | 83.8% / 90.1% | 79.4% / 89.6% | 0.0% / 2.5% |
| whitespace | 1797 / 287 | 0.989 | – / 0.989 / – | 90.2% / 94.9% | 87.2% / 94.8% | 0.0% / 3.1% |
| zero_width_space | 1657 / 273 | 0.988 | – / 0.988 / – | 89.9% / 94.6% | 87.4% / 94.3% | 0.7% / 4.0% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 4515 / 60 | 0.986 | – / 0.986 / – | 86.1% / 92.9% | 81.7% / 92.5% | 0.0% / 0.0% |
| 101-200 | 9479 / 2666 | 0.980 | – / 0.980 / – | 86.6% / 92.1% | 83.7% / 91.8% | 1.2% / 5.4% |
| 201-300 | 3261 / 893 | 0.985 | – / 0.985 / – | 83.6% / 89.8% | 80.2% / 89.7% | 0.9% / 4.3% |
| 301-400 | 2846 / 9 | 0.979 | – / 0.979 / – | 85.3% / 91.1% | 81.9% / 90.5% | 0.0% / 11.1% |
| >400 | 593 / 0 | 0.993 | – / 0.993 / – | 94.3% / 96.5% | 93.3% / 96.5% | – / – |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 3628 | – | – / – / – | – / – | – / – | 1.1% / 5.0% |
| greedy | 6660 / 0 | 0.993 | – / 0.993 / – | 93.7% / 96.7% | 91.8% / 96.6% | – / – |
| greedy+rep | 3694 / 0 | 0.998 | – / 0.998 / – | 97.0% / 99.2% | 94.9% / 99.1% | – / – |
| sampling | 6660 / 0 | 0.960 | – / 0.960 / – | 70.7% / 82.0% | 65.3% / 81.2% | – / – |
| sampling+rep | 3680 / 0 | 0.986 | – / 0.986 / – | 89.0% / 93.8% | 85.8% / 93.6% | – / – |

### all (20882 AI, 519 clean human, 3124 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.980 | 0.968 | 86.1% | 91.9% | 86.1% / 91.9% |
| p_modernbert | 0.980 | 0.968 | 86.1% | 91.9% | 86.1% / 91.9% |
| p_heuristic_baseline | 0.662 | 0.920 | 12.7% | 23.9% | 12.7% / 23.9% |

Fused at **our** thresholds: 1 % → TPR 82.8%, human FPR 0.4% (attacked humans 1.2%); 5 % → TPR 91.6%, human FPR 4.0% (attacked 5.2%), F1 0.952.

