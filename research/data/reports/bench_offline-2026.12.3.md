# Benchmark results: calibration 2026.12.3

Run `offline-2026.12.3` (offline re-score (ModernBERT logits from pipeline.bench.logits, no model run)), 2026-12-08T23:22:37+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 240 exact-or-near of 84676 texts; by split {'train': 108, 'adversarial': 57, 'calib': 35, 'test': 18, 'unseen_domain': 6, 'calib_x': 5, 'unseen_gen': 4, 'calib_ood': 4, 'test_x': 3}; 152 excluded from `independent`.


### independent (42195 AI, 34191 clean human, 8060 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.933 | 0.867 | 69.9% | 81.0% | – |
| p_modernbert | 0.933 | 0.867 | 69.9% | 81.0% | – |
| p_heuristic_baseline | 0.846 | 0.783 | 20.7% | 44.6% | – |

Fused at **our** thresholds: 1 % → TPR 26.2%, human FPR 0.0% (attacked humans 2.3%); 5 % → TPR 52.4%, human FPR 0.1% (attacked 5.2%), F1 0.683.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 8057 / 0 | 0.911 | – / 0.911 / – | 55.1% / 71.3% | 10.8% / 30.7% | – / – |
| ChatGPT | 8566 / 0 | 0.966 | – / 0.966 / – | 85.4% / 90.8% | 48.8% / 73.2% | – / – |
| Claude-instant | 8530 / 0 | 0.883 | – / 0.883 / – | 45.3% / 61.9% | 8.1% / 26.7% | – / – |
| Google-PaLM | 8550 / 0 | 0.972 | – / 0.972 / – | 80.0% / 89.7% | 28.7% / 62.0% | – / – |
| Llama-2-70b | 8492 / 0 | 0.975 | – / 0.975 / – | 83.0% / 90.6% | 33.6% / 67.9% | – / – |
| human | 0 / 42251 | – | – / – / – | – / – | – / – | 0.4% / 1.0% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 38173 / 8060 | 0.943 | – / 0.943 / – | 70.2% / 81.3% | 26.5% / 52.6% | 2.3% / 5.2% |
| arxiv | 999 / 7522 | 0.936 | – / 0.936 / – | 78.3% / 86.4% | 34.4% / 61.0% | 0.0% / 0.0% |
| writing_prompt | 1008 / 11755 | 0.924 | – / 0.924 / – | 64.6% / 75.8% | 19.4% / 46.1% | 0.0% / 0.2% |
| xsum | 1007 / 7190 | 0.939 | – / 0.939 / – | 63.8% / 77.3% | 14.6% / 46.3% | 0.0% / 0.0% |
| yelp_review | 1008 / 7724 | 0.938 | – / 0.938 / – | 62.6% / 73.5% | 25.2% / 45.7% | 0.0% / 0.0% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 1343 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 3255 / 0 | 0.920 | – / 0.920 / – | 49.9% / 70.3% | 3.3% / 23.9% | – / – |
| adversarial_character_word_human | 0 / 1344 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 3253 / 0 | 0.937 | – / 0.937 / – | 61.8% / 77.3% | 8.9% / 36.7% | – / – |
| adversarial_word_human | 0 / 1344 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 3260 / 0 | 0.880 | – / 0.880 / – | 46.0% / 61.9% | 10.0% / 25.1% | – / – |
| none | 15984 / 34191 | 0.983 | – / 0.983 / – | 83.9% / 91.8% | 39.3% / 69.8% | 0.0% / 0.1% |
| paraphrase_back_translation_human | 0 / 1343 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| paraphrase_back_translation_llm | 3138 / 0 | 0.685 | – / 0.685 / – | 14.4% / 25.8% | 1.3% / 6.1% | – / – |
| paraphrase_dipper_human | 0 / 1006 | – | – / – / – | – / – | – / – | 0.0% / 1.4% |
| paraphrase_dipper_llm | 3103 / 336 | 0.988 | – / 0.988 / – | 85.6% / 93.6% | 31.1% / 69.0% | 37.2% / 75.0% |
| paraphrase_polish_human | 0 / 1344 | – | – / – / – | – / – | – / – | 4.4% / 11.3% |
| paraphrase_polish_llm | 3262 / 0 | 0.982 | – / 0.982 / – | 80.9% / 91.3% | 32.7% / 60.3% | – / – |
| prompt_SICO | 3455 / 0 | 0.955 | – / 0.955 / – | 73.7% / 83.7% | 30.3% / 55.0% | – / – |
| prompt_few_shot | 3485 / 0 | 0.977 | – / 0.977 / – | 76.3% / 88.7% | 26.6% / 56.2% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 6038 / 2578 | 0.893 | – / 0.893 / – | 71.1% / 86.5% | 22.0% / 47.5% | 2.1% / 4.2% |
| 101-200 | 16563 / 16702 | 0.940 | – / 0.940 / – | 71.4% / 82.1% | 27.9% / 54.2% | 0.4% / 1.0% |
| 201-300 | 12699 / 16657 | 0.947 | – / 0.947 / – | 69.7% / 79.4% | 29.6% / 55.3% | 0.4% / 0.9% |
| 301-400 | 6893 / 6078 | 0.956 | – / 0.956 / – | 65.8% / 76.4% | 19.4% / 46.8% | 0.1% / 0.5% |
| >400 | 2 / 236 | 0.824 | – / 0.824 / – | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 999 / 1007 | 0.964 | – / 0.964 / – | 69.4% / 83.2% | 23.4% / 49.0% | 0.0% / 0.1% |
| Data_Mixing/llm_centered_mixing | 999 / 1008 | 0.931 | – / 0.931 / – | 51.4% / 71.0% | 7.2% / 28.3% | 0.0% / 0.0% |
| Data_Mixing/multi_llm_mixing | 996 / 1007 | 0.987 | – / 0.987 / – | 86.6% / 93.2% | 40.7% / 70.7% | 0.0% / 0.0% |
| Data_Mixing_Human/data_mixing_attacks | 993 / 1008 | 0.993 | – / 0.993 / – | 90.4% / 96.1% | 46.1% / 78.2% | 0.0% / 0.0% |
| Data_Mixing_Human/human_centered_mixing | 1003 / 1007 | 0.987 | – / 0.987 / – | 87.2% / 93.7% | 43.2% / 74.8% | 0.0% / 0.0% |
| Data_Mixing_Human/multi_human_mixing | 996 / 1007 | 0.987 | – / 0.987 / – | 86.6% / 93.2% | 40.7% / 70.7% | 0.0% / 0.0% |
| Direct_Prompt/direct_prompt | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_arxiv | 999 / 999 | 0.966 | – / 0.966 / – | 78.3% / 86.4% | 34.4% / 61.0% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_writing_prompt | 1008 / 998 | 0.908 | – / 0.908 / – | 64.6% / 75.8% | 19.4% / 46.1% | 0.1% / 0.3% |
| Multi_Domain/multi_domains_xsum | 1007 / 999 | 0.931 | – / 0.931 / – | 63.8% / 77.3% | 14.6% / 46.3% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_yelp_review | 1008 / 1000 | 0.908 | – / 0.908 / – | 62.6% / 73.5% | 25.2% / 45.7% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_ChatGPT | 1006 / 999 | 0.942 | – / 0.942 / – | 79.6% / 86.6% | 39.7% / 65.2% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Claude-instant | 1008 / 998 | 0.834 | – / 0.834 / – | 36.2% / 52.2% | 7.0% / 21.4% | 0.0% / 0.1% |
| Multi_LLM/multi_llms_Google-PaLM | 1007 / 997 | 0.963 | – / 0.963 / – | 74.1% / 86.5% | 23.1% / 52.6% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Llama-2-70b | 1002 / 1000 | 0.960 | – / 0.960 / – | 75.6% / 85.0% | 22.7% / 55.2% | 0.0% / 0.1% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 1008 / 1008 | 0.885 | – / 0.885 / – | 61.4% / 70.3% | 24.7% / 49.2% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 1007 / 1008 | 0.682 | – / 0.682 / – | 14.5% / 24.7% | 1.7% / 6.8% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 1006 / 1008 | 0.989 | – / 0.989 / – | 86.3% / 94.0% | 36.5% / 72.3% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_polish_llm | 1008 / 1008 | 0.984 | – / 0.984 / – | 84.8% / 93.1% | 41.0% / 70.6% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 94.2% | 43.8% / 75.4% | 13.6% / 28.1% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 1003 / 1007 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 1003 / 1006 | 0.987 | – / 0.987 / – | 87.0% / 93.5% | 43.2% / 74.9% | 0.0% / 1.4% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 4.7% / 12.0% |
| Perturbation_Attacks/perturbation_attacks_llm | 1004 / 1008 | 0.921 | – / 0.921 / – | 56.2% / 71.7% | 7.5% / 33.0% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_character_llm | 1005 / 1008 | 0.924 | – / 0.924 / – | 54.9% / 73.1% | 3.1% / 28.0% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_sent_llm | 1002 / 1008 | 0.942 | – / 0.942 / – | 65.5% / 79.0% | 10.2% / 41.7% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_word_llm | 1006 / 1008 | 0.893 | – / 0.893 / – | 49.3% / 64.8% | 10.5% / 27.5% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 1003 / 1007 | 0.987 | – / 0.987 / – | 86.8% / 94.2% | 43.9% / 75.4% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 1003 / 1008 | 0.987 | – / 0.987 / – | 86.9% / 93.6% | 43.1% / 74.9% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 1007 / 1008 | 0.961 | – / 0.961 / – | 78.8% / 86.5% | 37.9% / 63.0% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_attacks_llm | 1022 / 1008 | 0.969 | – / 0.969 / – | 79.0% / 87.7% | 34.1% / 62.1% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_few_shot_llm | 1005 / 1008 | 0.977 | – / 0.977 / – | 77.8% / 89.5% | 30.2% / 60.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_100 | 448 / 448 | 0.935 | – / 0.935 / – | 52.9% / 71.9% | 11.2% / 28.3% | 0.2% / 0.4% |
| Varying_Length/cross_length_120 | 448 / 450 | 0.918 | – / 0.918 / – | 51.6% / 70.1% | 14.1% / 33.9% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 446 / 448 | 0.908 | – / 0.908 / – | 54.3% / 67.7% | 13.2% / 32.1% | 0.0% / 0.0% |
| Varying_Length/cross_length_160 | 448 / 450 | 0.903 | – / 0.903 / – | 54.9% / 70.8% | 14.3% / 34.6% | 0.0% / 0.2% |
| Varying_Length/cross_length_180 | 449 / 450 | 0.896 | – / 0.896 / – | 55.5% / 70.4% | 13.8% / 34.1% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 440 / 443 | 0.964 | – / 0.964 / – | 45.2% / 74.3% | 0.5% / 11.6% | 0.2% / 1.1% |
| Varying_Length/cross_length_200 | 446 / 449 | 0.903 | – / 0.903 / – | 57.4% / 70.4% | 16.1% / 36.8% | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 444 / 448 | 0.890 | – / 0.890 / – | 57.7% / 68.0% | 17.6% / 38.5% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 449 / 449 | 0.893 | – / 0.893 / – | 57.9% / 70.6% | 15.4% / 35.9% | 0.0% / 0.2% |
| Varying_Length/cross_length_260 | 448 / 448 | 0.877 | – / 0.877 / – | 57.8% / 69.2% | 16.1% / 37.9% | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 445 / 450 | 0.893 | – / 0.893 / – | 59.8% / 72.1% | 14.8% / 37.1% | 0.0% / 0.0% |
| Varying_Length/cross_length_300 | 449 / 447 | 0.877 | – / 0.877 / – | 53.5% / 67.5% | 12.7% / 34.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_320 | 450 / 444 | 0.871 | – / 0.871 / – | 51.1% / 64.7% | 9.6% / 30.7% | 0.0% / 0.0% |
| Varying_Length/cross_length_340 | 450 / 444 | 0.884 | – / 0.884 / – | 52.4% / 65.8% | 3.3% / 28.4% | 0.0% / 0.0% |
| Varying_Length/cross_length_360 | 450 / 448 | 0.888 | – / 0.888 / – | 52.9% / 66.0% | 3.3% / 26.4% | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 447 / 447 | 0.979 | – / 0.979 / – | 61.5% / 87.7% | 1.6% / 17.2% | 0.0% / 0.9% |
| Varying_Length/cross_length_60 | 450 / 449 | 0.971 | – / 0.971 / – | 60.0% / 80.7% | 5.6% / 25.8% | 0.0% / 0.9% |
| Varying_Length/cross_length_80 | 450 / 449 | 0.947 | – / 0.947 / – | 54.7% / 74.9% | 11.6% / 28.9% | 0.0% / 0.4% |

### all (42328 AI, 34209 clean human, 8061 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.934 | 0.867 | 70.0% | 81.0% | – |
| p_modernbert | 0.934 | 0.867 | 70.0% | 81.0% | – |
| p_heuristic_baseline | 0.846 | 0.783 | 20.7% | 44.5% | – |

Fused at **our** thresholds: 1 % → TPR 26.3%, human FPR 0.0% (attacked humans 2.3%); 5 % → TPR 52.5%, human FPR 0.1% (attacked 5.2%), F1 0.684.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 6936 exact, 7625 exact-or-near of 59981 texts; by split {'test': 3613, 'adversarial': 1590, 'unseen_gen': 1530, 'unseen_domain': 639, 'calib_ood': 162, 'train': 68, 'calib': 11, 'test_x': 7, 'calib_x': 5}; 246 excluded from `independent`.


### independent (30454 AI, 29271 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.944 | 0.872 | 61.1% | 77.3% | – |
| p_modernbert | 0.944 | 0.871 | 61.2% | 77.7% | – |
| p_heuristic_baseline | 0.497 | 0.675 | 5.9% | 11.5% | – |

Fused at **our** thresholds: 1 % → TPR 30.7%, human FPR 0.1% (attacked humans –); 5 % → TPR 61.1%, human FPR 1.0% (attacked –), F1 0.754.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 919 / 0 | 0.952 | – / 0.952 / – | 52.0% / 75.2% | 9.2% / 52.0% | – / – |
| 30B | 935 / 0 | 0.934 | – / 0.935 / – | 45.8% / 68.2% | 7.7% / 45.8% | – / – |
| 65B | 929 / 0 | 0.931 | – / 0.931 / – | 43.2% / 68.0% | 7.2% / 43.2% | – / – |
| 7B | 922 / 0 | 0.961 | – / 0.961 / – | 57.4% / 79.0% | 9.4% / 57.4% | – / – |
| GLM130B | 918 / 0 | 0.971 | – / 0.972 / – | 69.4% / 85.8% | 13.5% / 69.4% | – / – |
| bloom_7b | 866 / 0 | 0.989 | – / 0.989 / – | 91.2% / 95.7% | 80.4% / 91.2% | – / – |
| flan_t5_base | 943 / 0 | 0.901 | – / 0.901 / – | 27.7% / 52.1% | 3.9% / 27.7% | – / – |
| flan_t5_large | 940 / 0 | 0.894 | – / 0.894 / – | 27.7% / 53.2% | 2.9% / 27.7% | – / – |
| flan_t5_small | 932 / 0 | 0.890 | – / 0.890 / – | 25.1% / 47.0% | 4.1% / 25.1% | – / – |
| flan_t5_xl | 911 / 0 | 0.913 | – / 0.913 / – | 35.0% / 62.8% | 4.2% / 35.0% | – / – |
| flan_t5_xxl | 932 / 0 | 0.948 | – / 0.948 / – | 59.8% / 78.8% | 11.2% / 59.8% | – / – |
| gpt-3.5-trubo | 2262 / 0 | 0.989 | – / 0.989 / – | 84.8% / 95.0% | 42.0% / 84.8% | – / – |
| gpt4 | 800 / 0 | 0.969 | – / 0.969 / – | 74.6% / 88.0% | 34.8% / 74.6% | – / – |
| gpt4_para | 799 / 0 | 0.835 | – / 0.835 / – | 26.7% / 46.4% | 7.9% / 26.7% | – / – |
| gpt_j | 762 / 0 | 0.994 | – / 0.994 / – | 92.9% / 97.2% | 80.6% / 92.9% | – / – |
| gpt_neox | 679 / 0 | 0.994 | – / 0.994 / – | 91.5% / 97.3% | 80.7% / 91.5% | – / – |
| human | 0 / 29271 | – | – / – / – | – / – | – / – | 0.1% / 1.0% |
| human_para | 800 / 0 | 0.570 | – / 0.569 / – | 3.8% / 10.2% | 0.4% / 3.8% | – / – |
| opt_1.3b | 906 / 0 | 0.970 | – / 0.970 / – | 74.3% / 86.3% | 49.6% / 74.3% | – / – |
| opt_125m | 885 / 0 | 0.944 | – / 0.944 / – | 50.7% / 72.4% | 24.7% / 50.7% | – / – |
| opt_13b | 807 / 0 | 0.986 | – / 0.986 / – | 85.5% / 92.9% | 72.9% / 85.5% | – / – |
| opt_2.7b | 901 / 0 | 0.982 | – / 0.982 / – | 84.0% / 91.6% | 69.6% / 84.0% | – / – |
| opt_30b | 906 / 0 | 0.985 | – / 0.985 / – | 86.5% / 92.8% | 71.4% / 86.5% | – / – |
| opt_350m | 885 / 0 | 0.975 | – / 0.975 / – | 78.2% / 87.5% | 60.9% / 78.2% | – / – |
| opt_6.7b | 886 / 0 | 0.969 | – / 0.969 / – | 73.4% / 84.9% | 49.4% / 73.4% | – / – |
| opt_iml_30b | 903 / 0 | 0.976 | – / 0.976 / – | 77.0% / 89.1% | 56.8% / 77.0% | – / – |
| opt_iml_max_1.3b | 925 / 0 | 0.956 | – / 0.956 / – | 59.5% / 79.2% | 32.9% / 59.5% | – / – |
| t0_11b | 882 / 0 | 0.937 | – / 0.937 / – | 45.2% / 69.5% | 9.3% / 45.2% | – / – |
| t0_3b | 942 / 0 | 0.931 | – / 0.931 / – | 44.3% / 66.8% | 7.5% / 44.3% | – / – |
| text-davinci-002 | 2169 / 0 | 0.949 | – / 0.949 / – | 55.1% / 77.5% | 15.0% / 55.1% | – / – |
| text-davinci-003 | 2208 / 0 | 0.977 | – / 0.977 / – | 76.0% / 89.6% | 32.9% / 76.0% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| cmv | 2512 / 2354 | 0.995 | – / 0.995 / – | 69.0% / 85.1% | 35.5% / 69.0% | 0.0% / 0.0% |
| cnn | 600 / 200 | 0.776 | – / 0.776 / – | 17.7% / 27.3% | 1.5% / 17.7% | 0.0% / 0.0% |
| dialogsum | 600 / 162 | 0.714 | – / 0.714 / – | 47.0% / 65.5% | 19.0% / 47.0% | 0.6% / 13.0% |
| eli5 | 3193 / 3154 | 0.974 | – / 0.974 / – | 60.4% / 77.3% | 28.8% / 60.4% | 0.0% / 0.5% |
| hswag | 3053 / 3272 | 0.942 | – / 0.942 / – | 74.5% / 90.4% | 40.5% / 74.5% | 0.2% / 3.2% |
| imdb | 599 / 200 | 0.904 | – / 0.904 / – | 41.4% / 53.1% | 20.5% / 41.4% | 0.0% / 0.5% |
| pubmed | 600 / 200 | 0.771 | – / 0.771 / – | 34.0% / 47.0% | 16.3% / 34.0% | 0.0% / 1.0% |
| roct | 3186 / 3275 | 0.945 | – / 0.945 / – | 64.9% / 79.1% | 28.9% / 64.9% | 0.0% / 0.3% |
| sci_gen | 2239 / 2524 | 0.992 | – / 0.992 / – | 84.3% / 96.2% | 52.6% / 84.3% | 0.0% / 1.0% |
| squad | 2495 / 2428 | 0.954 | – / 0.954 / – | 51.5% / 74.7% | 24.8% / 51.5% | 0.0% / 0.8% |
| tldr | 2441 / 2533 | 0.967 | – / 0.967 / – | 81.0% / 92.7% | 49.4% / 81.0% | 0.3% / 3.2% |
| wp | 3135 / 3099 | 0.996 | – / 0.996 / – | 58.9% / 75.9% | 26.5% / 58.9% | 0.0% / 0.1% |
| xsum | 3254 / 3218 | 0.982 | – / 0.982 / – | 52.8% / 75.5% | 18.4% / 52.8% | 0.0% / 0.2% |
| yelp | 2547 / 2652 | 0.952 | – / 0.952 / – | 41.2% / 54.7% | 24.1% / 41.2% | 0.0% / 0.1% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 28855 / 29271 | 0.957 | – / 0.957 / – | 63.7% / 80.1% | 32.2% / 63.7% | 0.1% / 1.0% |
| paraphrase_gpt35 | 1599 / 0 | 0.702 | – / 0.702 / – | 15.2% / 28.3% | 4.1% / 15.2% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 13033 / 12945 | 0.875 | – / 0.875 / – | 45.8% / 68.1% | 15.1% / 45.8% | 0.1% / 1.7% |
| 101-200 | 6539 / 7167 | 0.966 | – / 0.966 / – | 73.3% / 84.9% | 44.7% / 73.3% | 0.1% / 0.8% |
| 201-300 | 3662 / 3282 | 0.985 | – / 0.985 / – | 75.1% / 85.7% | 45.6% / 75.1% | 0.0% / 0.1% |
| 301-400 | 2003 / 1815 | 0.983 | – / 0.983 / – | 71.2% / 83.0% | 41.0% / 71.2% | 0.0% / 0.1% |
| >400 | 5217 / 4062 | 0.989 | – / 0.989 / – | 70.4% / 82.8% | 37.9% / 70.4% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 762 | – | – / – / – | – / – | – / – | 0.1% / 3.1% |
| ood_gpt4: | 800 / 0 | 0.969 | – / 0.969 / – | 74.6% / 88.0% | 34.8% / 74.6% | – / – |
| ood_gpt4_para: | 1599 / 0 | 0.702 | – / 0.702 / – | 15.2% / 28.3% | 4.1% / 15.2% | – / – |
| test | 0 / 28509 | – | – / – / – | – / – | – / – | 0.1% / 0.9% |
| test:continuation | 24204 / 0 | 0.952 | – / 0.952 / – | 60.6% / 77.5% | 31.8% / 60.6% | – / – |
| test:specified | 1891 / 0 | 0.986 | – / 0.986 / – | 76.3% / 92.8% | 28.0% / 76.3% | – / – |
| test:topical | 1960 / 0 | 0.990 | – / 0.990 / – | 84.7% / 95.6% | 39.8% / 84.7% | – / – |

### all (30469 AI, 29502 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.944 | 0.872 | 61.2% | 77.4% | – |
| p_modernbert | 0.944 | 0.871 | 61.3% | 77.7% | – |
| p_heuristic_baseline | 0.497 | 0.674 | 5.9% | 11.5% | – |

Fused at **our** thresholds: 1 % → TPR 30.7%, human FPR 0.1% (attacked humans –); 5 % → TPR 61.1%, human FPR 1.0% (attacked –), F1 0.754.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 8804 exact, 10765 exact-or-near of 99999 texts; by split {'test': 6560, 'adversarial': 3033, 'unseen_gen': 909, 'train': 151, 'calib': 85, 'calib_x': 14, 'calib_ood': 8, 'unseen_domain': 5}; 258 excluded from `independent`.


### independent (83245 AI, 5844 clean human, 10334 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.979 | 0.965 | 83.7% | 92.6% | 83.1% / 92.4% |
| p_modernbert | 0.979 | 0.965 | 83.7% | 92.6% | 83.1% / 92.6% |
| p_heuristic_baseline | 0.641 | 0.911 | 10.5% | 26.0% | 13.1% / 26.3% |

Fused at **our** thresholds: 1 % → TPR 46.2%, human FPR 0.0% (attacked humans 0.0%); 5 % → TPR 77.4%, human FPR 0.4% (attacked 0.6%), F1 0.872.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| chatgpt | 3499 / 0 | 0.999 | – / 0.999 / – | 97.7% / 99.4% | 68.5% / 95.3% | – / – |
| cohere | 3571 / 0 | 0.933 | – / 0.933 / – | 39.7% / 67.2% | 8.6% / 27.8% | – / – |
| cohere-chat | 3554 / 0 | 0.970 | – / 0.970 / – | 71.4% / 85.8% | 34.2% / 62.2% | – / – |
| gpt2 | 10620 / 0 | 0.981 | – / 0.982 / – | 82.0% / 91.2% | 38.7% / 75.5% | – / – |
| gpt3 | 3553 / 0 | 0.988 | – / 0.988 / – | 81.4% / 94.9% | 21.3% / 68.5% | – / – |
| gpt4 | 3598 / 0 | 0.982 | – / 0.982 / – | 78.0% / 91.5% | 36.2% / 70.2% | – / – |
| human | 0 / 16178 | – | – / – / – | – / – | – / – | 0.0% / 0.6% |
| llama-chat | 11212 / 0 | 0.992 | – / 0.992 / – | 86.6% / 95.9% | 48.5% / 79.9% | – / – |
| mistral | 10554 / 0 | 0.973 | – / 0.973 / – | 81.0% / 88.6% | 42.2% / 75.5% | – / – |
| mistral-chat | 10595 / 0 | 0.996 | – / 0.996 / – | 93.3% / 98.4% | 57.2% / 87.8% | – / – |
| mpt | 11304 / 0 | 0.979 | – / 0.979 / – | 84.8% / 91.3% | 53.8% / 80.7% | – / – |
| mpt-chat | 11185 / 0 | 0.995 | – / 0.995 / – | 91.1% / 97.6% | 56.9% / 85.8% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 20694 / 3628 | 0.985 | – / 0.985 / – | 91.6% / 97.4% | 68.6% / 87.2% | 0.1% / 1.6% |
| books | 20921 / 4901 | 0.986 | – / 0.986 / – | 83.8% / 91.0% | 44.2% / 78.8% | 0.0% / 0.0% |
| news | 20918 / 4899 | 0.968 | – / 0.968 / – | 74.4% / 86.6% | 33.0% / 67.0% | 0.0% / 0.0% |
| poetry | 20712 / 2750 | 0.990 | – / 0.990 / – | 85.3% / 95.3% | 39.3% / 76.8% | 0.1% / 1.0% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 5507 / 854 | 0.986 | – / 0.986 / – | 85.6% / 93.4% | 53.4% / 80.8% | 0.0% / 0.2% |
| article_deletion | 5385 / 837 | 0.963 | – / 0.963 / – | 79.4% / 86.6% | 46.2% / 73.8% | 0.0% / 0.0% |
| homoglyph | 5312 / 852 | 0.988 | – / 0.988 / – | 86.9% / 93.8% | 55.1% / 81.6% | 0.0% / 0.4% |
| insert_paragraphs | 4771 / 852 | 0.988 | – / 0.988 / – | 87.0% / 94.3% | 56.5% / 82.7% | 0.0% / 0.4% |
| none | 20385 / 5844 | 0.990 | – / 0.990 / – | 86.6% / 95.2% | 44.4% / 79.4% | 0.0% / 0.4% |
| number | 4561 / 871 | 0.989 | – / 0.989 / – | 87.9% / 94.3% | 55.8% / 83.3% | 0.0% / 0.1% |
| paraphrase | 4647 / 876 | 0.974 | – / 0.974 / – | 68.2% / 86.2% | 21.9% / 57.1% | 0.2% / 4.7% |
| perplexity_misspelling | 4826 / 832 | 0.985 | – / 0.985 / – | 85.6% / 92.8% | 53.2% / 80.9% | 0.0% / 0.4% |
| synonym | 4704 / 856 | 0.963 | – / 0.963 / – | 74.7% / 86.4% | 33.2% / 66.8% | 0.0% / 0.0% |
| upper_lower | 4706 / 841 | 0.975 | – / 0.975 / – | 80.5% / 89.6% | 37.5% / 74.5% | 0.0% / 0.0% |
| whitespace | 10890 / 1818 | 0.990 | – / 0.990 / – | 85.7% / 94.7% | 47.1% / 79.0% | 0.1% / 0.5% |
| zero_width_space | 7551 / 845 | 0.985 | – / 0.985 / – | 84.0% / 92.3% | 50.4% / 79.1% | 0.0% / 0.2% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 8902 / 65 | 0.992 | – / 0.992 / – | 85.6% / 95.9% | 48.5% / 77.1% | 0.0% / 0.0% |
| 101-200 | 29603 / 4817 | 0.977 | – / 0.977 / – | 84.7% / 94.4% | 48.8% / 77.3% | 0.1% / 1.2% |
| 201-300 | 18265 / 5995 | 0.987 | – / 0.987 / – | 84.3% / 92.9% | 44.3% / 77.8% | 0.0% / 0.3% |
| 301-400 | 21886 / 1771 | 0.978 | – / 0.978 / – | 81.7% / 89.0% | 41.9% / 77.7% | 0.0% / 0.3% |
| >400 | 4589 / 3530 | 0.988 | – / 0.988 / – | 81.1% / 90.0% | 53.6% / 76.7% | 0.0% / 0.2% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 16178 | – | – / – / – | – / – | – / – | 0.0% / 0.6% |
| greedy | 30705 / 0 | 0.991 | – / 0.991 / – | 87.8% / 95.7% | 37.4% / 81.3% | – / – |
| greedy+rep | 10863 / 0 | 0.997 | – / 0.997 / – | 95.4% / 98.7% | 68.0% / 92.0% | – / – |
| sampling | 19785 / 0 | 0.955 | – / 0.955 / – | 64.2% / 80.2% | 27.9% / 55.6% | – / – |
| sampling+rep | 21892 / 0 | 0.993 | – / 0.993 / – | 89.9% / 96.3% | 64.4% / 84.5% | – / – |

### all (83462 AI, 5850 clean human, 10354 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.979 | 0.965 | 83.8% | 92.5% | 83.1% / 92.5% |
| p_modernbert | 0.979 | 0.965 | 83.8% | 92.6% | 83.1% / 92.6% |
| p_heuristic_baseline | 0.641 | 0.912 | 10.5% | 26.1% | 13.1% / 26.4% |

Fused at **our** thresholds: 1 % → TPR 46.3%, human FPR 0.0% (attacked humans 0.0%); 5 % → TPR 77.5%, human FPR 0.4% (attacked 0.6%), F1 0.873.

