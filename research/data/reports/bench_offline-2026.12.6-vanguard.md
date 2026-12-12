# Benchmark results: calibration 2026.12.6-vanguard

Run `offline-2026.12.6-vanguard` (offline re-score (ModernBERT logits from pipeline.bench.logits, no model run)), 2026-12-12T17:48:56+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 240 exact-or-near of 84676 texts; by split {'train': 108, 'adversarial': 57, 'calib': 35, 'test': 18, 'unseen_domain': 6, 'calib_x': 5, 'unseen_gen': 4, 'calib_ood': 4, 'test_x': 3}; 152 excluded from `independent`.


### independent (8023 AI, 7522 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.984 | 0.944 | 92.3% | 96.5% | – |
| p_modernbert | 0.984 | 0.944 | 92.3% | 96.5% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.4% | 48.5% | – |

Fused at **our** thresholds: 1 % → TPR 90.9%, human FPR 0.4% (attacked humans 10.4%); 5 % → TPR 94.3%, human FPR 2.4% (attacked 16.9%), F1 0.940.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 21 / 0 | 0.962 | – / 0.962 / – | 71.4% / 95.2% | 66.7% / 81.0% | – / – |
| ChatGPT | 1910 / 0 | 0.988 | – / 0.988 / – | 94.3% / 96.3% | 93.5% / 95.1% | – / – |
| Claude-instant | 1957 / 0 | 0.992 | – / 0.992 / – | 92.2% / 97.1% | 90.4% / 94.2% | – / – |
| Google-PaLM | 2221 / 0 | 0.987 | – / 0.987 / – | 87.5% / 95.2% | 85.3% / 91.6% | – / – |
| Llama-2-70b | 1914 / 0 | 0.994 | – / 0.994 / – | 96.1% / 97.6% | 95.3% / 96.8% | – / – |
| human | 0 / 9484 | – | – / – / – | – / – | – / – | 2.5% / 5.4% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 6989 / 1962 | 0.991 | – / 0.991 / – | 92.5% / 96.6% | 91.2% / 94.4% | 10.4% / 16.9% |
| arxiv | 999 / 7522 | 0.987 | – / 0.987 / – | 90.4% / 95.4% | 88.2% / 93.2% | 0.4% / 2.4% |
| writing_prompt | 20 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| xsum | 10 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| yelp_review | 5 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 321 | – | – / – / – | – / – | – / – | 0.0% / 0.9% |
| adversarial_character_llm | 599 / 0 | 0.997 | – / 0.997 / – | 96.0% / 98.0% | 94.7% / 97.5% | – / – |
| adversarial_character_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 1.2% |
| adversarial_character_word_llm | 556 / 0 | 0.999 | – / 0.999 / – | 98.2% / 99.5% | 96.4% / 98.9% | – / – |
| adversarial_word_human | 0 / 336 | – | – / – / – | – / – | – / – | 0.0% / 0.6% |
| adversarial_word_llm | 581 / 0 | 0.992 | – / 0.992 / – | 93.6% / 97.9% | 91.0% / 96.2% | – / – |
| none | 3123 / 7522 | 0.999 | – / 0.999 / – | 97.8% / 100.0% | 97.4% / 98.8% | 0.4% / 2.4% |
| paraphrase_back_translation_human | 0 / 335 | – | – / – / – | – / – | – / – | 0.3% / 2.7% |
| paraphrase_back_translation_llm | 563 / 0 | 0.903 | – / 0.903 / – | 44.8% / 66.1% | 38.5% / 54.4% | – / – |
| paraphrase_dipper_human | 0 / 251 | – | – / – / – | – / – | – / – | 4.0% / 16.3% |
| paraphrase_dipper_llm | 556 / 17 | 0.992 | – / 0.992 / – | 84.7% / 96.4% | 81.7% / 89.2% | 82.4% / 88.2% |
| paraphrase_polish_human | 0 / 366 | – | – / – / – | – / – | – / – | 49.2% / 70.5% |
| paraphrase_polish_llm | 610 / 0 | 0.999 | – / 0.999 / – | 98.4% / 99.5% | 98.2% / 99.0% | – / – |
| prompt_SICO | 670 / 0 | 1.000 | – / 1.000 / – | 99.6% / 99.7% | 99.6% / 99.6% | – / – |
| prompt_few_shot | 765 / 0 | 0.988 | – / 0.988 / – | 90.8% / 95.2% | 88.5% / 93.1% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 1227 / 279 | 0.982 | – / 0.982 / – | 90.7% / 98.0% | 88.8% / 95.4% | 14.7% / 21.9% |
| 101-200 | 5269 / 6857 | 0.991 | – / 0.991 / – | 93.2% / 96.6% | 91.7% / 94.8% | 2.2% / 5.4% |
| 201-300 | 1479 / 2327 | 0.989 | – / 0.989 / – | 90.3% / 94.8% | 89.5% / 91.5% | 1.7% / 3.2% |
| 301-400 | 48 / 20 | 0.998 | – / 0.998 / – | 95.8% / 100.0% | 93.8% / 95.8% | 20.0% / 35.0% |
| >400 | 0 / 1 | – | – / – / – | – / – | – / – | 0.0% / 100.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 241 / 756 | 0.996 | – / 0.996 / – | 96.3% / 98.3% | 95.4% / 97.9% | 0.8% / 4.5% |
| Data_Mixing/llm_centered_mixing | 1 / 252 | 0.971 | – / 0.971 / – | 0.0% / 100.0% | 0.0% / 0.0% | 0.0% / 1.2% |
| Data_Mixing/multi_llm_mixing | 48 / 252 | 0.999 | – / 0.999 / – | 95.8% / 100.0% | 95.8% / 97.9% | 0.0% / 0.8% |
| Data_Mixing_Human/data_mixing_attacks | 296 / 503 | 0.999 | – / 0.999 / – | 97.6% / 100.0% | 97.3% / 98.6% | 1.8% / 6.6% |
| Data_Mixing_Human/human_centered_mixing | 250 / 251 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 3.6% / 12.4% |
| Data_Mixing_Human/multi_human_mixing | 48 / 252 | 0.999 | – / 0.999 / – | 95.8% / 100.0% | 95.8% / 97.9% | 0.0% / 0.8% |
| Direct_Prompt/direct_prompt | 251 / 252 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 0.0% / 1.2% |
| Multi_Domain/multi_domains_arxiv | 999 / 999 | 0.987 | – / 0.987 / – | 90.4% / 95.4% | 88.2% / 93.2% | 0.2% / 1.4% |
| Multi_Domain/multi_domains_writing_prompt | 20 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_xsum | 10 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_Domain/multi_domains_yelp_review | 5 / 0 | 0.999 | – / 0.999 / – | 100.0% / 100.0% | 100.0% / 100.0% | – / – |
| Multi_LLM/multi_llms_ChatGPT | 250 / 250 | 0.977 | – / 0.977 / – | 91.6% / 93.6% | 90.0% / 92.8% | 0.0% / 0.4% |
| Multi_LLM/multi_llms_Claude-instant | 252 / 250 | 0.989 | – / 0.989 / – | 87.3% / 94.8% | 85.7% / 91.3% | 0.0% / 0.8% |
| Multi_LLM/multi_llms_Google-PaLM | 283 / 250 | 0.979 | – / 0.979 / – | 84.8% / 92.6% | 82.3% / 90.5% | 0.4% / 2.4% |
| Multi_LLM/multi_llms_Llama-2-70b | 246 / 250 | 0.992 | – / 0.992 / – | 95.5% / 97.6% | 94.7% / 97.2% | 0.8% / 1.2% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 252 / 252 | 0.966 | – / 0.966 / – | 75.0% / 86.5% | 71.0% / 78.6% | 0.0% / 1.2% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 251 / 252 | 0.907 | – / 0.907 / – | 43.0% / 65.7% | 37.8% / 51.8% | 0.0% / 1.2% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 250 / 252 | 0.992 | – / 0.992 / – | 86.0% / 96.8% | 82.8% / 89.2% | 0.0% / 1.2% |
| Paraphrase_Attacks/paraphrase_polish_llm | 255 / 252 | 0.998 | – / 0.998 / – | 98.0% / 99.2% | 97.6% / 98.4% | 0.0% / 1.2% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 225 / 193 | 0.999 | – / 0.999 / – | 97.8% / 100.0% | 97.3% / 99.1% | 31.1% / 43.0% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 251 / 251 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 0.4% / 2.8% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 251 / 251 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 4.0% / 16.3% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 251 / 274 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 48.9% / 70.1% |
| Perturbation_Attacks/perturbation_attacks_llm | 248 / 252 | 0.995 | – / 0.995 / – | 96.8% / 98.4% | 93.5% / 98.0% | 0.0% / 1.2% |
| Perturbation_Attacks/perturbation_character_llm | 249 / 252 | 0.998 | – / 0.998 / – | 96.4% / 98.4% | 95.6% / 98.0% | 0.0% / 1.2% |
| Perturbation_Attacks/perturbation_sent_llm | 246 / 252 | 0.998 | – / 0.998 / – | 97.2% / 98.8% | 95.5% / 98.0% | 0.0% / 1.2% |
| Perturbation_Attacks/perturbation_word_llm | 250 / 252 | 0.992 | – / 0.992 / – | 92.8% / 98.0% | 90.0% / 96.0% | 0.0% / 1.2% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 225 / 237 | 0.999 | – / 0.999 / – | 97.8% / 100.0% | 97.3% / 99.1% | 0.0% / 1.3% |
| Perturbation_Attacks_Human/perturbation_character_human | 251 / 252 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 0.0% / 0.8% |
| Perturbation_Attacks_Human/perturbation_sent_human | 251 / 252 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 0.0% / 1.2% |
| Perturbation_Attacks_Human/perturbation_word_human | 251 / 252 | 0.999 | – / 0.999 / – | 98.0% / 100.0% | 97.6% / 98.8% | 0.0% / 0.4% |
| Prompt_Attacks/prompt_ICO_llm | 261 / 252 | 1.000 | – / 1.000 / – | 99.6% / 99.6% | 99.6% / 99.6% | 0.0% / 1.2% |
| Prompt_Attacks/prompt_attacks_llm | 285 / 252 | 0.993 | – / 0.993 / – | 93.7% / 96.8% | 93.0% / 95.1% | 0.0% / 1.2% |
| Prompt_Attacks/prompt_few_shot_llm | 299 / 252 | 0.985 | – / 0.985 / – | 89.6% / 94.0% | 87.0% / 91.3% | 0.0% / 1.2% |
| Varying_Length/cross_length_100 | 2 / 28 | 0.983 | – / 0.983 / – | 50.0% / 100.0% | 50.0% / 50.0% | 3.6% / 14.3% |
| Varying_Length/cross_length_120 | 2 / 21 | 0.661 | – / 0.661 / – | 0.0% / 50.0% | 0.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 1 / 18 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_160 | 3 / 17 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_180 | 1 / 13 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 1 / 16 | 0.974 | – / 0.974 / – | 0.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_200 | 0 / 8 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 1 / 3 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 2 / 3 | 1.000 | – / 1.000 / – | 100.0% / 100.0% | 100.0% / 100.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_260 | 0 / 1 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 0 / 2 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 0 / 35 | – | – / – / – | – / – | – / – | 0.0% / 14.3% |
| Varying_Length/cross_length_60 | 2 / 38 | 0.980 | – / 0.980 / – | 50.0% / 100.0% | 0.0% / 50.0% | 0.0% / 5.3% |
| Varying_Length/cross_length_80 | 6 / 30 | 0.998 | – / 0.998 / – | 83.3% / 100.0% | 83.3% / 100.0% | 0.0% / 0.0% |

### all (8122 AI, 7525 clean human, 1962 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.985 | 0.945 | 92.4% | 96.5% | – |
| p_modernbert | 0.985 | 0.945 | 92.4% | 96.5% | – |
| p_heuristic_baseline | 0.853 | 0.763 | 30.3% | 48.4% | – |

Fused at **our** thresholds: 1 % → TPR 91.0%, human FPR 0.4% (attacked humans 10.4%); 5 % → TPR 94.3%, human FPR 2.4% (attacked 16.9%), F1 0.941.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 6936 exact, 7625 exact-or-near of 59981 texts; by split {'test': 3613, 'adversarial': 1590, 'unseen_gen': 1530, 'unseen_domain': 639, 'calib_ood': 162, 'train': 68, 'calib': 11, 'test_x': 7, 'calib_x': 5}; 246 excluded from `independent`.


### independent (2839 AI, 2724 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.946 | 0.887 | 65.1% | 81.0% | – |
| p_modernbert | 0.946 | 0.887 | 65.2% | 81.3% | – |
| p_heuristic_baseline | 0.480 | 0.676 | 5.0% | 12.3% | – |

Fused at **our** thresholds: 1 % → TPR 65.4%, human FPR 1.0% (attacked humans –); 5 % → TPR 80.0%, human FPR 4.4% (attacked –), F1 0.868.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 81 / 0 | 0.975 | – / 0.976 / – | 74.1% / 86.4% | 74.1% / 85.2% | – / – |
| 30B | 92 / 0 | 0.964 | – / 0.964 / – | 59.8% / 84.8% | 59.8% / 83.7% | – / – |
| 65B | 93 / 0 | 0.964 | – / 0.964 / – | 57.0% / 81.7% | 57.0% / 80.6% | – / – |
| 7B | 89 / 0 | 0.980 | – / 0.980 / – | 71.9% / 89.9% | 74.2% / 89.9% | – / – |
| GLM130B | 76 / 0 | 0.992 | – / 0.993 / – | 75.0% / 98.7% | 77.6% / 97.4% | – / – |
| bloom_7b | 65 / 0 | 0.999 | – / 0.999 / – | 95.4% / 100.0% | 95.4% / 100.0% | – / – |
| flan_t5_base | 93 / 0 | 0.961 | – / 0.961 / – | 44.1% / 76.3% | 44.1% / 74.2% | – / – |
| flan_t5_large | 94 / 0 | 0.959 | – / 0.959 / – | 46.8% / 72.3% | 46.8% / 71.3% | – / – |
| flan_t5_small | 93 / 0 | 0.956 | – / 0.956 / – | 38.7% / 72.0% | 39.8% / 71.0% | – / – |
| flan_t5_xl | 86 / 0 | 0.953 | – / 0.953 / – | 39.5% / 73.3% | 39.5% / 73.3% | – / – |
| flan_t5_xxl | 94 / 0 | 0.990 | – / 0.990 / – | 75.5% / 96.8% | 75.5% / 92.6% | – / – |
| gpt-3.5-trubo | 95 / 0 | 0.997 | – / 0.997 / – | 91.6% / 97.9% | 91.6% / 97.9% | – / – |
| gpt4 | 200 / 0 | 0.995 | – / 0.995 / – | 90.5% / 96.5% | 90.5% / 96.5% | – / – |
| gpt4_para | 200 / 0 | 0.888 | – / 0.888 / – | 24.0% / 57.5% | 24.5% / 52.5% | – / – |
| gpt_j | 54 / 0 | 0.996 | – / 0.996 / – | 96.3% / 98.1% | 96.3% / 98.1% | – / – |
| gpt_neox | 36 / 0 | 0.995 | – / 0.995 / – | 91.7% / 97.2% | 91.7% / 94.4% | – / – |
| human | 0 / 2724 | – | – / – / – | – / – | – / – | 1.0% / 4.4% |
| human_para | 200 / 0 | 0.567 | – / 0.567 / – | 2.5% / 7.0% | 2.5% / 7.0% | – / – |
| opt_1.3b | 85 / 0 | 0.987 | – / 0.988 / – | 88.2% / 92.9% | 88.2% / 92.9% | – / – |
| opt_125m | 78 / 0 | 0.987 | – / 0.988 / – | 79.5% / 91.0% | 79.5% / 91.0% | – / – |
| opt_13b | 75 / 0 | 0.997 | – / 0.997 / – | 94.7% / 97.3% | 94.7% / 96.0% | – / – |
| opt_2.7b | 86 / 0 | 0.996 | – / 0.996 / – | 93.0% / 96.5% | 93.0% / 96.5% | – / – |
| opt_30b | 86 / 0 | 0.997 | – / 0.997 / – | 94.2% / 97.7% | 94.2% / 96.5% | – / – |
| opt_350m | 83 / 0 | 0.999 | – / 0.999 / – | 97.6% / 98.8% | 97.6% / 98.8% | – / – |
| opt_6.7b | 85 / 0 | 0.981 | – / 0.981 / – | 72.9% / 87.1% | 72.9% / 87.1% | – / – |
| opt_iml_30b | 87 / 0 | 0.985 | – / 0.985 / – | 78.2% / 90.8% | 80.5% / 90.8% | – / – |
| opt_iml_max_1.3b | 94 / 0 | 0.982 | – / 0.982 / – | 71.3% / 88.3% | 71.3% / 86.2% | – / – |
| t0_11b | 94 / 0 | 0.964 | – / 0.964 / – | 50.0% / 76.6% | 50.0% / 74.5% | – / – |
| t0_3b | 94 / 0 | 0.964 | – / 0.964 / – | 51.1% / 77.7% | 51.1% / 75.5% | – / – |
| text-davinci-002 | 59 / 0 | 0.982 | – / 0.982 / – | 64.4% / 88.1% | 64.4% / 88.1% | – / – |
| text-davinci-003 | 92 / 0 | 0.993 | – / 0.993 / – | 92.4% / 96.7% | 92.4% / 96.7% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| pubmed | 600 / 200 | 0.866 | – / 0.866 / – | 39.0% / 53.7% | 39.2% / 52.0% | 1.0% / 1.5% |
| sci_gen | 2239 / 2524 | 0.979 | – / 0.980 / – | 72.1% / 88.4% | 72.4% / 87.4% | 1.0% / 4.7% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 2439 / 2724 | 0.981 | – / 0.981 / – | 73.6% / 89.1% | 73.9% / 88.2% | 1.0% / 4.4% |
| paraphrase_gpt35 | 400 / 0 | 0.728 | – / 0.727 / – | 13.2% / 32.2% | 13.5% / 29.8% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 858 / 324 | 0.907 | – / 0.907 / – | 48.4% / 76.0% | 48.6% / 73.9% | 1.2% / 11.4% |
| 101-200 | 971 / 1802 | 0.899 | – / 0.899 / – | 60.1% / 72.8% | 60.5% / 72.3% | 1.3% / 4.3% |
| 201-300 | 393 / 545 | 0.976 | – / 0.976 / – | 79.1% / 89.1% | 79.1% / 88.0% | 0.0% / 1.1% |
| 301-400 | 156 / 44 | 0.982 | – / 0.982 / – | 82.7% / 95.5% | 83.3% / 93.6% | 0.0% / 2.3% |
| >400 | 461 / 9 | 0.994 | – / 0.994 / – | 88.7% / 96.1% | 89.2% / 95.9% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 200 | – | – / – / – | – / – | – / – | 1.0% / 1.5% |
| ood_gpt4: | 200 / 0 | 0.995 | – / 0.995 / – | 90.5% / 96.5% | 90.5% / 96.5% | – / – |
| ood_gpt4_para: | 400 / 0 | 0.728 | – / 0.727 / – | 13.2% / 32.2% | 13.5% / 29.8% | – / – |
| test | 0 / 2524 | – | – / – / – | – / – | – / – | 1.0% / 4.7% |
| test:continuation | 2239 / 0 | 0.980 | – / 0.980 / – | 72.1% / 88.4% | 72.4% / 87.4% | – / – |

### all (2848 AI, 2738 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.946 | 0.887 | 65.1% | 81.1% | – |
| p_modernbert | 0.946 | 0.887 | 65.2% | 81.3% | – |
| p_heuristic_baseline | 0.480 | 0.675 | 5.0% | 12.2% | – |

Fused at **our** thresholds: 1 % → TPR 65.4%, human FPR 1.0% (attacked humans –); 5 % → TPR 80.0%, human FPR 4.4% (attacked –), F1 0.868.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 8804 exact, 10765 exact-or-near of 99999 texts; by split {'test': 6560, 'adversarial': 3033, 'unseen_gen': 909, 'train': 151, 'calib': 85, 'calib_x': 14, 'calib_ood': 8, 'unseen_domain': 5}; 258 excluded from `independent`.


### independent (20694 AI, 517 clean human, 3111 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.987 | 0.975 | 89.9% | 94.8% | 89.9% / 94.8% |
| p_modernbert | 0.987 | 0.975 | 89.9% | 94.8% | 89.9% / 94.8% |
| p_heuristic_baseline | 0.661 | 0.919 | 12.7% | 24.0% | 12.7% / 24.0% |

Fused at **our** thresholds: 1 % → TPR 90.0%, human FPR 1.2% (attacked humans 2.2%); 5 % → TPR 94.5%, human FPR 4.1% (attacked 5.6%), F1 0.967.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| chatgpt | 1208 / 0 | 1.000 | – / 1.000 / – | 99.5% / 99.8% | 99.6% / 99.8% | – / – |
| cohere | 1166 / 0 | 0.944 | – / 0.944 / – | 48.5% / 71.0% | 48.7% / 69.6% | – / – |
| cohere-chat | 1216 / 0 | 0.989 | – / 0.989 / – | 88.7% / 93.9% | 89.0% / 93.8% | – / – |
| gpt2 | 2453 / 0 | 0.990 | – / 0.990 / – | 89.0% / 94.7% | 89.1% / 94.1% | – / – |
| gpt3 | 1231 / 0 | 0.993 | – / 0.993 / – | 86.7% / 95.1% | 86.7% / 94.7% | – / – |
| gpt4 | 1194 / 0 | 0.994 | – / 0.994 / – | 92.0% / 96.6% | 92.0% / 96.2% | – / – |
| human | 0 / 3628 | – | – / – / – | – / – | – / – | 2.1% / 5.3% |
| llama-chat | 2421 / 0 | 1.000 | – / 1.000 / – | 99.5% / 99.9% | 99.5% / 99.9% | – / – |
| mistral | 2509 / 0 | 0.980 | – / 0.980 / – | 86.2% / 92.8% | 86.4% / 92.5% | – / – |
| mistral-chat | 2454 / 0 | 0.998 | – / 0.998 / – | 97.6% / 99.2% | 97.6% / 99.1% | – / – |
| mpt | 2468 / 0 | 0.981 | – / 0.981 / – | 85.3% / 91.5% | 85.4% / 91.2% | – / – |
| mpt-chat | 2374 / 0 | 0.998 | – / 0.998 / – | 98.7% / 99.5% | 98.7% / 99.4% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 20694 / 3628 | 0.989 | – / 0.989 / – | 89.9% / 94.8% | 90.0% / 94.5% | 2.1% / 5.3% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 1797 / 273 | 0.992 | – / 0.992 / – | 91.1% / 95.4% | 91.2% / 95.2% | 1.1% / 3.7% |
| article_deletion | 1605 / 276 | 0.976 | – / 0.976 / – | 85.5% / 91.0% | 85.5% / 90.7% | 0.4% / 1.8% |
| homoglyph | 1780 / 285 | 0.993 | – / 0.993 / – | 92.3% / 96.5% | 92.4% / 96.2% | 1.4% / 3.5% |
| insert_paragraphs | 1698 / 279 | 0.992 | – / 0.992 / – | 91.7% / 95.8% | 91.8% / 95.6% | 1.1% / 3.2% |
| none | 1696 / 517 | 0.991 | – / 0.991 / – | 92.7% / 95.8% | 92.7% / 95.7% | 1.2% / 4.1% |
| number | 1673 / 293 | 0.993 | – / 0.993 / – | 92.3% / 95.8% | 92.3% / 95.5% | 1.4% / 4.1% |
| paraphrase | 1748 / 277 | 0.984 | – / 0.984 / – | 80.9% / 91.4% | 81.1% / 90.9% | 15.9% / 31.0% |
| perplexity_misspelling | 1725 / 293 | 0.991 | – / 0.991 / – | 90.8% / 95.1% | 91.0% / 94.8% | 1.0% / 3.4% |
| synonym | 1769 / 290 | 0.986 | – / 0.986 / – | 86.7% / 93.9% | 86.9% / 93.4% | 0.3% / 2.1% |
| upper_lower | 1749 / 285 | 0.989 | – / 0.989 / – | 89.6% / 94.7% | 89.6% / 94.2% | 0.4% / 3.2% |
| whitespace | 1797 / 287 | 0.991 | – / 0.991 / – | 92.7% / 95.9% | 92.8% / 95.7% | 0.7% / 2.4% |
| zero_width_space | 1657 / 273 | 0.992 | – / 0.992 / – | 92.8% / 96.5% | 92.8% / 96.3% | 1.1% / 3.3% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 4515 / 60 | 0.991 | – / 0.991 / – | 88.5% / 94.2% | 88.5% / 93.8% | 1.7% / 5.0% |
| 101-200 | 9479 / 2666 | 0.988 | – / 0.988 / – | 90.5% / 95.2% | 90.6% / 95.0% | 2.0% / 5.7% |
| 201-300 | 3261 / 893 | 0.991 | – / 0.991 / – | 88.9% / 93.9% | 89.1% / 93.5% | 2.2% / 4.4% |
| 301-400 | 2846 / 9 | 0.987 | – / 0.987 / – | 90.1% / 95.0% | 90.2% / 94.9% | 11.1% / 11.1% |
| >400 | 593 / 0 | 0.997 | – / 0.997 / – | 96.3% / 97.6% | 96.3% / 97.1% | – / – |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 3628 | – | – / – / – | – / – | – / – | 2.1% / 5.3% |
| greedy | 6660 / 0 | 0.995 | – / 0.995 / – | 94.0% / 97.2% | 94.0% / 97.1% | – / – |
| greedy+rep | 3694 / 0 | 0.999 | – / 0.999 / – | 98.5% / 99.4% | 98.5% / 99.4% | – / – |
| sampling | 6660 / 0 | 0.975 | – / 0.975 / – | 78.5% / 88.4% | 78.7% / 87.8% | – / – |
| sampling+rep | 3680 / 0 | 0.995 | – / 0.995 / – | 94.7% / 97.5% | 94.8% / 97.2% | – / – |

### all (20882 AI, 519 clean human, 3124 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.987 | 0.975 | 90.0% | 94.9% | 90.0% / 94.9% |
| p_modernbert | 0.987 | 0.975 | 90.0% | 94.9% | 90.0% / 94.9% |
| p_heuristic_baseline | 0.662 | 0.920 | 12.7% | 23.9% | 12.7% / 23.9% |

Fused at **our** thresholds: 1 % → TPR 90.1%, human FPR 1.2% (attacked humans 2.2%); 5 % → TPR 94.6%, human FPR 4.0% (attacked 5.5%), F1 0.967.

