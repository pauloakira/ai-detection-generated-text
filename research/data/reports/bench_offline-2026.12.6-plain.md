# Benchmark results: calibration 2026.12.6-plain

Run `offline-2026.12.6-plain` (offline re-score (ModernBERT logits from pipeline.bench.logits, no model run)), 2026-12-12T18:05:56+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 240 exact-or-near of 84676 texts; by split {'train': 108, 'adversarial': 57, 'calib': 35, 'test': 18, 'unseen_domain': 6, 'calib_x': 5, 'unseen_gen': 4, 'calib_ood': 4, 'test_x': 3}; 152 excluded from `independent`.


### independent (8023 AI, 7522 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.952 | 0.888 | 78.7% | 86.3% | – |
| p_modernbert | 0.952 | 0.888 | 78.7% | 86.3% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.4% | 48.5% | – |

Fused at **our** thresholds: 1 % → TPR 72.0%, human FPR 0.2% (attacked humans 5.7%); 5 % → TPR 82.1%, human FPR 2.4% (attacked 10.1%), F1 0.879.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 21 / 0 | 0.912 | – / 0.912 / – | 66.7% / 81.0% | 42.9% / 76.2% | – / – |
| ChatGPT | 1910 / 0 | 0.970 | – / 0.970 / – | 86.9% / 90.8% | 83.0% / 88.2% | – / – |
| Claude-instant | 1957 / 0 | 0.912 | – / 0.912 / – | 63.2% / 74.0% | 51.7% / 67.9% | – / – |
| Google-PaLM | 2221 / 0 | 0.958 | – / 0.958 / – | 77.8% / 86.8% | 69.7% / 82.0% | – / – |
| Llama-2-70b | 1914 / 0 | 0.983 | – / 0.983 / – | 87.7% / 93.7% | 84.6% / 90.6% | – / – |
| human | 0 / 9484 | – | – / – / – | – / – | – / – | 1.4% / 4.0% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 6989 / 1962 | 0.958 | – / 0.958 / – | 79.6% / 86.9% | 73.0% / 83.0% | 5.7% / 10.1% |
| arxiv | 999 / 7522 | 0.937 | – / 0.937 / – | 71.7% / 81.3% | 64.0% / 75.3% | 0.2% / 2.4% |
| writing_prompt | 20 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| xsum | 10 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| yelp_review | 5 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 321 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 599 / 0 | 0.963 | – / 0.963 / – | 74.1% / 87.3% | 62.3% / 79.6% | – / – |
| adversarial_character_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 556 / 0 | 0.965 | – / 0.965 / – | 71.2% / 84.2% | 61.3% / 77.9% | – / – |
| adversarial_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 581 / 0 | 0.857 | – / 0.857 / – | 36.7% / 57.1% | 25.3% / 45.3% | – / – |
| none | 3123 / 7522 | 0.990 | – / 0.990 / – | 93.4% / 96.3% | 87.9% / 95.5% | 0.2% / 2.4% |
| paraphrase_back_translation_human | 0 / 335 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| paraphrase_back_translation_llm | 563 / 0 | 0.726 | – / 0.726 / – | 15.1% / 33.4% | 9.1% / 20.2% | – / – |
| paraphrase_dipper_human | 0 / 251 | – | – / – / – | – / – | – / – | 4.8% / 18.7% |
| paraphrase_dipper_llm | 556 / 17 | 0.989 | – / 0.989 / – | 88.7% / 93.7% | 82.0% / 91.0% | 82.4% / 94.1% |
| paraphrase_polish_human | 0 / 366 | – | – / – / – | – / – | – / – | 23.5% / 37.2% |
| paraphrase_polish_llm | 610 / 0 | 0.986 | – / 0.986 / – | 89.5% / 95.1% | 83.4% / 92.5% | – / – |
| prompt_SICO | 670 / 0 | 0.990 | – / 0.990 / – | 91.9% / 96.0% | 87.3% / 93.1% | – / – |
| prompt_few_shot | 765 / 0 | 0.964 | – / 0.964 / – | 79.5% / 86.0% | 74.2% / 81.7% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 1227 / 279 | 0.934 | – / 0.934 / – | 84.1% / 91.4% | 77.9% / 87.6% | 14.0% / 26.2% |
| 101-200 | 5269 / 6857 | 0.954 | – / 0.954 / – | 77.7% / 85.7% | 70.3% / 81.1% | 1.1% / 3.7% |
| 201-300 | 1479 / 2327 | 0.949 | – / 0.949 / – | 78.4% / 84.4% | 74.0% / 81.1% | 0.5% / 2.2% |
| 301-400 | 48 / 20 | 0.922 | – / 0.922 / – | 70.8% / 81.2% | 39.6% / 77.1% | 0.0% / 0.0% |
| >400 | 0 / 1 | – | – / – / – | – / – | – / – | 100.0% / 100.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 241 / 756 | 0.963 | – / 0.963 / – | 80.5% / 87.6% | 72.6% / 83.4% | 0.4% / 2.2% |
| Data_Mixing/llm_centered_mixing | 1 / 252 | 0.864 | – / 0.864 / – | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 1.6% |
| Data_Mixing/multi_llm_mixing | 48 / 252 | 0.996 | – / 0.996 / – | 95.8% / 97.9% | 85.4% / 97.9% | 0.0% / 2.0% |
| Data_Mixing_Human/data_mixing_attacks | 296 / 503 | 0.991 | – / 0.991 / – | 93.9% / 96.6% | 87.5% / 95.9% | 0.8% / 5.0% |
| Data_Mixing_Human/human_centered_mixing | 250 / 251 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 1.6% / 8.0% |
| Data_Mixing_Human/multi_human_mixing | 48 / 252 | 0.996 | – / 0.996 / – | 95.8% / 97.9% | 85.4% / 97.9% | 0.0% / 2.0% |
| Direct_Prompt/direct_prompt | 251 / 252 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 0.0% / 1.6% |
| Multi_Domain/multi_domains_arxiv | 999 / 999 | 0.937 | – / 0.937 / – | 71.7% / 81.3% | 64.0% / 75.3% | 0.3% / 1.7% |
| Multi_Domain/multi_domains_writing_prompt | 20 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_xsum | 10 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_yelp_review | 5 / 0 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_LLM/multi_llms_ChatGPT | 250 / 250 | 0.964 | – / 0.964 / – | 82.8% / 90.4% | 78.4% / 85.6% | 0.0% / 1.2% |
| Multi_LLM/multi_llms_Claude-instant | 252 / 250 | 0.877 | – / 0.877 / – | 48.0% / 66.3% | 39.7% / 56.3% | 0.0% / 1.2% |
| Multi_LLM/multi_llms_Google-PaLM | 283 / 250 | 0.932 | – / 0.932 / – | 66.8% / 77.0% | 60.8% / 69.3% | 0.0% / 1.6% |
| Multi_LLM/multi_llms_Llama-2-70b | 246 / 250 | 0.981 | – / 0.981 / – | 85.0% / 92.7% | 80.5% / 88.6% | 0.4% / 1.6% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 252 / 252 | 0.897 | – / 0.897 / – | 64.7% / 73.4% | 56.3% / 68.7% | 0.0% / 1.6% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 251 / 252 | 0.717 | – / 0.717 / – | 13.9% / 31.9% | 8.4% / 19.1% | 0.0% / 1.6% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 250 / 252 | 0.990 | – / 0.990 / – | 89.2% / 93.6% | 82.8% / 91.2% | 0.0% / 1.6% |
| Paraphrase_Attacks/paraphrase_polish_llm | 255 / 252 | 0.986 | – / 0.986 / – | 91.0% / 96.1% | 85.5% / 94.1% | 0.0% / 1.6% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 225 / 193 | 0.991 | – / 0.991 / – | 93.8% / 96.0% | 89.3% / 95.6% | 17.6% / 25.4% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 251 / 251 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 251 / 251 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 4.8% / 18.7% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 251 / 274 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 24.1% / 37.6% |
| Perturbation_Attacks/perturbation_attacks_llm | 248 / 252 | 0.938 | – / 0.938 / – | 62.5% / 77.8% | 48.8% / 69.8% | 0.0% / 1.6% |
| Perturbation_Attacks/perturbation_character_llm | 249 / 252 | 0.964 | – / 0.964 / – | 75.1% / 88.4% | 62.7% / 81.1% | 0.0% / 1.6% |
| Perturbation_Attacks/perturbation_sent_llm | 246 / 252 | 0.964 | – / 0.964 / – | 71.1% / 85.0% | 61.4% / 78.0% | 0.0% / 1.6% |
| Perturbation_Attacks/perturbation_word_llm | 250 / 252 | 0.870 | – / 0.870 / – | 35.2% / 57.6% | 23.6% / 44.8% | 0.0% / 1.6% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 225 / 237 | 0.991 | – / 0.991 / – | 93.8% / 96.0% | 89.3% / 95.6% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 251 / 252 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 251 / 252 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 251 / 252 | 0.990 | – / 0.990 / – | 93.6% / 96.4% | 88.0% / 95.6% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 261 / 252 | 0.990 | – / 0.990 / – | 92.3% / 96.2% | 88.1% / 93.5% | 0.0% / 1.6% |
| Prompt_Attacks/prompt_attacks_llm | 285 / 252 | 0.975 | – / 0.975 / – | 82.5% / 88.4% | 77.9% / 84.6% | 0.0% / 1.6% |
| Prompt_Attacks/prompt_few_shot_llm | 299 / 252 | 0.953 | – / 0.953 / – | 75.9% / 82.9% | 71.2% / 77.9% | 0.0% / 1.6% |
| Varying_Length/cross_length_100 | 2 / 28 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 50.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_120 | 2 / 21 | 0.408 | – / 0.408 / – | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 1 / 18 | 0.998 | – / 0.998 / – | 100.0% / 100.0% | 0.0% / 100.0% | 0.0% / 5.6% |
| Varying_Length/cross_length_160 | 3 / 17 | 0.982 | – / 0.982 / – | 33.3% / 100.0% | 0.0% / 66.7% | 0.0% / 0.0% |
| Varying_Length/cross_length_180 | 1 / 13 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 1 / 16 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 62.5% |
| Varying_Length/cross_length_200 | 0 / 8 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 1 / 3 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 2 / 3 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_260 | 0 / 1 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 0 / 2 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 0 / 35 | – | – / – / – | – / – | – / – | 5.7% / 37.1% |
| Varying_Length/cross_length_60 | 2 / 38 | 0.917 | – / 0.917 / – | 0.0% / 50.0% | 0.0% / 50.0% | 0.0% / 7.9% |
| Varying_Length/cross_length_80 | 6 / 30 | 0.926 | – / 0.926 / – | 83.3% / 83.3% | 50.0% / 83.3% | 0.0% / 0.0% |

### all (8122 AI, 7525 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.952 | 0.890 | 78.9% | 86.4% | – |
| p_modernbert | 0.952 | 0.890 | 78.9% | 86.4% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.3% | 48.4% | – |

Fused at **our** thresholds: 1 % → TPR 72.2%, human FPR 0.2% (attacked humans 5.7%); 5 % → TPR 82.3%, human FPR 2.4% (attacked 10.1%), F1 0.880.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 6936 exact, 7625 exact-or-near of 59981 texts; by split {'test': 3613, 'adversarial': 1590, 'unseen_gen': 1530, 'unseen_domain': 639, 'calib_ood': 162, 'train': 68, 'calib': 11, 'test_x': 7, 'calib_x': 5}; 246 excluded from `independent`.


### independent (2839 AI, 2724 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.929 | 0.867 | 52.9% | 76.4% | – |
| p_modernbert | 0.929 | 0.867 | 52.9% | 76.5% | – |
| p_heuristic_baseline | 0.480 | 0.676 | 5.0% | 12.3% | – |

Fused at **our** thresholds: 1 % → TPR 57.7%, human FPR 1.3% (attacked humans –); 5 % → TPR 75.5%, human FPR 4.9% (attacked –), F1 0.838.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 81 / 0 | 0.970 | – / 0.971 / – | 59.3% / 82.7% | 69.1% / 81.5% | – / – |
| 30B | 92 / 0 | 0.955 | – / 0.956 / – | 46.7% / 77.2% | 52.2% / 77.2% | – / – |
| 65B | 93 / 0 | 0.954 | – / 0.954 / – | 45.2% / 78.5% | 51.6% / 78.5% | – / – |
| 7B | 89 / 0 | 0.974 | – / 0.974 / – | 55.1% / 86.5% | 59.6% / 86.5% | – / – |
| GLM130B | 76 / 0 | 0.981 | – / 0.981 / – | 65.8% / 90.8% | 71.1% / 89.5% | – / – |
| bloom_7b | 65 / 0 | 0.997 | – / 0.997 / – | 93.8% / 98.5% | 95.4% / 98.5% | – / – |
| flan_t5_base | 93 / 0 | 0.965 | – / 0.965 / – | 23.7% / 76.3% | 36.6% / 76.3% | – / – |
| flan_t5_large | 94 / 0 | 0.962 | – / 0.962 / – | 23.4% / 80.9% | 33.0% / 76.6% | – / – |
| flan_t5_small | 93 / 0 | 0.960 | – / 0.960 / – | 32.3% / 75.3% | 38.7% / 73.1% | – / – |
| flan_t5_xl | 86 / 0 | 0.949 | – / 0.949 / – | 23.3% / 76.7% | 31.4% / 73.3% | – / – |
| flan_t5_xxl | 94 / 0 | 0.983 | – / 0.983 / – | 68.1% / 90.4% | 73.4% / 90.4% | – / – |
| gpt-3.5-trubo | 95 / 0 | 0.996 | – / 0.996 / – | 94.7% / 96.8% | 94.7% / 96.8% | – / – |
| gpt4 | 200 / 0 | 0.942 | – / 0.942 / – | 50.0% / 74.5% | 53.5% / 74.5% | – / – |
| gpt4_para | 200 / 0 | 0.774 | – / 0.774 / – | 8.0% / 25.0% | 10.5% / 24.5% | – / – |
| gpt_j | 54 / 0 | 0.993 | – / 0.993 / – | 92.6% / 98.1% | 92.6% / 98.1% | – / – |
| gpt_neox | 36 / 0 | 0.987 | – / 0.987 / – | 66.7% / 94.4% | 83.3% / 94.4% | – / – |
| human | 0 / 2724 | – | – / – / – | – / – | – / – | 1.3% / 4.9% |
| human_para | 200 / 0 | 0.548 | – / 0.548 / – | 1.5% / 7.5% | 1.5% / 7.0% | – / – |
| opt_1.3b | 85 / 0 | 0.980 | – / 0.980 / – | 76.5% / 91.8% | 81.2% / 91.8% | – / – |
| opt_125m | 78 / 0 | 0.953 | – / 0.954 / – | 48.7% / 70.5% | 53.8% / 67.9% | – / – |
| opt_13b | 75 / 0 | 0.994 | – / 0.994 / – | 89.3% / 97.3% | 92.0% / 97.3% | – / – |
| opt_2.7b | 86 / 0 | 0.991 | – / 0.991 / – | 84.9% / 96.5% | 88.4% / 95.3% | – / – |
| opt_30b | 86 / 0 | 0.996 | – / 0.996 / – | 94.2% / 98.8% | 94.2% / 98.8% | – / – |
| opt_350m | 83 / 0 | 0.989 | – / 0.989 / – | 81.9% / 95.2% | 88.0% / 95.2% | – / – |
| opt_6.7b | 85 / 0 | 0.974 | – / 0.975 / – | 75.3% / 87.1% | 78.8% / 87.1% | – / – |
| opt_iml_30b | 87 / 0 | 0.983 | – / 0.983 / – | 71.3% / 89.7% | 78.2% / 88.5% | – / – |
| opt_iml_max_1.3b | 94 / 0 | 0.971 | – / 0.971 / – | 57.4% / 80.9% | 61.7% / 79.8% | – / – |
| t0_11b | 94 / 0 | 0.976 | – / 0.976 / – | 44.7% / 88.3% | 51.1% / 86.2% | – / – |
| t0_3b | 94 / 0 | 0.975 | – / 0.975 / – | 40.4% / 86.2% | 50.0% / 84.0% | – / – |
| text-davinci-002 | 59 / 0 | 0.970 | – / 0.971 / – | 61.0% / 84.7% | 66.1% / 84.7% | – / – |
| text-davinci-003 | 92 / 0 | 0.995 | – / 0.995 / – | 88.0% / 98.9% | 90.2% / 96.7% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| pubmed | 600 / 200 | 0.809 | – / 0.809 / – | 19.8% / 35.7% | 21.8% / 35.3% | 1.5% / 4.5% |
| sci_gen | 2239 / 2524 | 0.976 | – / 0.976 / – | 61.8% / 87.3% | 67.4% / 86.3% | 1.3% / 4.9% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 2439 / 2724 | 0.973 | – / 0.973 / – | 60.8% / 86.2% | 66.2% / 85.3% | 1.3% / 4.9% |
| paraphrase_gpt35 | 400 / 0 | 0.661 | – / 0.661 / – | 4.8% / 16.2% | 6.0% / 15.8% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 858 / 324 | 0.880 | – / 0.880 / – | 33.8% / 76.2% | 41.5% / 74.6% | 2.8% / 15.1% |
| 101-200 | 971 / 1802 | 0.879 | – / 0.879 / – | 48.0% / 65.8% | 51.6% / 65.2% | 1.3% / 4.2% |
| 201-300 | 393 / 545 | 0.956 | – / 0.956 / – | 65.6% / 80.9% | 69.7% / 80.7% | 0.2% / 1.3% |
| 301-400 | 156 / 44 | 0.968 | – / 0.968 / – | 80.1% / 87.8% | 84.6% / 87.2% | 2.3% / 4.5% |
| >400 | 461 / 9 | 0.984 | – / 0.985 / – | 79.0% / 91.1% | 81.6% / 90.7% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 200 | – | – / – / – | – / – | – / – | 1.5% / 4.5% |
| ood_gpt4: | 200 / 0 | 0.942 | – / 0.942 / – | 50.0% / 74.5% | 53.5% / 74.5% | – / – |
| ood_gpt4_para: | 400 / 0 | 0.661 | – / 0.661 / – | 4.8% / 16.2% | 6.0% / 15.8% | – / – |
| test | 0 / 2524 | – | – / – / – | – / – | – / – | 1.3% / 4.9% |
| test:continuation | 2239 / 0 | 0.976 | – / 0.976 / – | 61.8% / 87.3% | 67.4% / 86.3% | – / – |

### all (2848 AI, 2738 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.929 | 0.867 | 53.0% | 76.4% | – |
| p_modernbert | 0.929 | 0.868 | 53.0% | 76.5% | – |
| p_heuristic_baseline | 0.480 | 0.675 | 5.0% | 12.2% | – |

Fused at **our** thresholds: 1 % → TPR 57.8%, human FPR 1.3% (attacked humans –); 5 % → TPR 75.6%, human FPR 4.9% (attacked –), F1 0.838.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 8804 exact, 10765 exact-or-near of 99999 texts; by split {'test': 6560, 'adversarial': 3033, 'unseen_gen': 909, 'train': 151, 'calib': 85, 'calib_x': 14, 'calib_ood': 8, 'unseen_domain': 5}; 258 excluded from `independent`.


### independent (20694 AI, 517 clean human, 3111 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.979 | 0.969 | 84.9% | 91.6% | 84.9% / 91.6% |
| p_modernbert | 0.979 | 0.969 | 84.9% | 91.6% | 84.9% / 91.6% |
| p_heuristic_baseline | 0.661 | 0.919 | 12.7% | 24.0% | 12.7% / 24.0% |

Fused at **our** thresholds: 1 % → TPR 83.8%, human FPR 0.6% (attacked humans 1.5%); 5 % → TPR 91.5%, human FPR 4.8% (attacked 6.3%), F1 0.950.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| chatgpt | 1208 / 0 | 0.996 | – / 0.996 / – | 96.5% / 98.4% | 96.1% / 98.4% | – / – |
| cohere | 1166 / 0 | 0.927 | – / 0.927 / – | 48.2% / 66.0% | 45.8% / 65.5% | – / – |
| cohere-chat | 1216 / 0 | 0.982 | – / 0.982 / – | 83.1% / 90.5% | 82.4% / 90.5% | – / – |
| gpt2 | 2453 / 0 | 0.979 | – / 0.979 / – | 80.8% / 89.6% | 79.4% / 89.4% | – / – |
| gpt3 | 1231 / 0 | 0.990 | – / 0.990 / – | 85.5% / 95.3% | 83.8% / 95.2% | – / – |
| gpt4 | 1194 / 0 | 0.976 | – / 0.976 / – | 82.0% / 89.7% | 80.8% / 89.4% | – / – |
| human | 0 / 3628 | – | – / – / – | – / – | – / – | 1.4% / 6.1% |
| llama-chat | 2421 / 0 | 0.999 | – / 0.999 / – | 98.7% / 99.5% | 98.6% / 99.5% | – / – |
| mistral | 2509 / 0 | 0.962 | – / 0.962 / – | 74.9% / 84.0% | 73.1% / 83.8% | – / – |
| mistral-chat | 2454 / 0 | 0.996 | – / 0.996 / – | 94.9% / 98.0% | 94.3% / 97.9% | – / – |
| mpt | 2468 / 0 | 0.972 | – / 0.972 / – | 77.4% / 88.7% | 75.1% / 88.5% | – / – |
| mpt-chat | 2374 / 0 | 0.998 | – / 0.998 / – | 97.6% / 99.3% | 97.4% / 99.2% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 20694 / 3628 | 0.981 | – / 0.981 / – | 84.9% / 91.6% | 83.8% / 91.5% | 1.4% / 6.1% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 1797 / 273 | 0.983 | – / 0.983 / – | 85.5% / 92.7% | 84.8% / 92.6% | 0.7% / 4.0% |
| article_deletion | 1605 / 276 | 0.960 | – / 0.960 / – | 79.7% / 85.2% | 78.7% / 85.2% | 0.0% / 0.7% |
| homoglyph | 1780 / 285 | 0.988 | – / 0.988 / – | 88.5% / 93.6% | 87.3% / 93.6% | 0.7% / 4.2% |
| insert_paragraphs | 1698 / 279 | 0.986 | – / 0.986 / – | 87.9% / 93.2% | 87.0% / 93.1% | 0.0% / 5.7% |
| none | 1696 / 517 | 0.987 | – / 0.987 / – | 88.6% / 94.2% | 87.9% / 94.0% | 0.6% / 4.8% |
| number | 1673 / 293 | 0.986 | – / 0.986 / – | 87.0% / 93.1% | 85.7% / 92.9% | 0.3% / 5.5% |
| paraphrase | 1748 / 277 | 0.976 | – / 0.976 / – | 76.1% / 89.1% | 74.1% / 88.8% | 12.6% / 29.2% |
| perplexity_misspelling | 1725 / 293 | 0.981 | – / 0.981 / – | 84.9% / 91.1% | 83.9% / 90.8% | 0.7% / 4.1% |
| synonym | 1769 / 290 | 0.967 | – / 0.967 / – | 76.2% / 85.6% | 74.7% / 85.5% | 0.0% / 1.4% |
| upper_lower | 1749 / 285 | 0.987 | – / 0.987 / – | 87.2% / 93.6% | 86.3% / 93.4% | 0.7% / 6.7% |
| whitespace | 1797 / 287 | 0.986 | – / 0.986 / – | 87.9% / 94.0% | 86.9% / 93.9% | 0.0% / 3.8% |
| zero_width_space | 1657 / 273 | 0.988 | – / 0.988 / – | 89.6% / 94.1% | 88.4% / 94.1% | 1.1% / 4.8% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 4515 / 60 | 0.987 | – / 0.987 / – | 85.3% / 93.3% | 84.0% / 93.2% | 0.0% / 3.3% |
| 101-200 | 9479 / 2666 | 0.979 | – / 0.979 / – | 85.1% / 91.5% | 84.1% / 91.4% | 1.4% / 6.1% |
| 201-300 | 3261 / 893 | 0.982 | – / 0.982 / – | 82.6% / 89.6% | 81.3% / 89.5% | 1.3% / 6.3% |
| 301-400 | 2846 / 9 | 0.978 | – / 0.978 / – | 84.3% / 90.5% | 83.1% / 90.4% | 11.1% / 11.1% |
| >400 | 593 / 0 | 0.994 | – / 0.994 / – | 94.4% / 97.6% | 94.4% / 97.5% | – / – |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 3628 | – | – / – / – | – / – | – / – | 1.4% / 6.1% |
| greedy | 6660 / 0 | 0.992 | – / 0.992 / – | 93.0% / 96.1% | 92.6% / 96.1% | – / – |
| greedy+rep | 3694 / 0 | 0.997 | – / 0.997 / – | 95.9% / 98.7% | 95.2% / 98.7% | – / – |
| sampling | 6660 / 0 | 0.959 | – / 0.959 / – | 69.4% / 81.7% | 67.7% / 81.4% | – / – |
| sampling+rep | 3680 / 0 | 0.987 | – / 0.987 / – | 87.4% / 94.4% | 85.7% / 94.3% | – / – |

### all (20882 AI, 519 clean human, 3124 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.979 | 0.969 | 85.0% | 91.7% | 85.0% / 91.7% |
| p_modernbert | 0.979 | 0.969 | 85.0% | 91.7% | 85.0% / 91.7% |
| p_heuristic_baseline | 0.662 | 0.920 | 12.7% | 23.9% | 12.7% / 23.9% |

Fused at **our** thresholds: 1 % → TPR 83.9%, human FPR 0.6% (attacked humans 1.5%); 5 % → TPR 91.6%, human FPR 4.8% (attacked 6.3%), F1 0.951.

