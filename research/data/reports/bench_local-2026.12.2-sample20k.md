# Benchmark results: calibration 2026.12.2

Run `local-2026.12.2-sample20k` (local), 2026-12-07T22:44:28+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 16 exact-or-near of 6666 texts; by split {'train': 11, 'adversarial': 4, 'unseen_domain': 1}; 11 excluded from `independent`.


### independent (3314 AI, 2705 clean human, 627 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.909 | 0.852 | 66.2% | 79.1% | – |
| p_lm_features_gpt2 | 0.722 | 0.682 | 19.6% | 33.7% | – |
| p_modernbert | 0.931 | 0.868 | 69.4% | 80.4% | – |
| p_classical_tfidf | 0.702 | 0.697 | 14.3% | 24.6% | – |

Fused at **our** thresholds: 1 % → TPR 22.4%, human FPR 0.3% (attacked humans 3.3%); 5 % → TPR 67.2%, human FPR 1.1% (attacked 8.8%), F1 0.792.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 627 / 0 | 0.885 | 0.690 / 0.920 / 0.643 | 50.6% / 70.5% | 7.2% / 52.5% | – / – |
| ChatGPT | 659 / 0 | 0.952 | 0.690 / 0.962 / 0.757 | 81.9% / 90.0% | 29.7% / 82.9% | – / – |
| Claude-instant | 681 / 0 | 0.834 | 0.521 / 0.873 / 0.702 | 40.2% / 59.2% | 16.3% / 40.7% | – / – |
| Google-PaLM | 653 / 0 | 0.952 | 0.786 / 0.969 / 0.738 | 78.3% / 87.1% | 28.5% / 79.2% | – / – |
| Llama-2-70b | 694 / 0 | 0.962 | 0.848 / 0.977 / 0.695 | 79.5% / 88.8% | 29.3% / 80.5% | – / – |
| human | 0 / 3332 | – | – / – / – | – / – | – / – | 0.9% / 2.6% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 2976 / 627 | 0.918 | 0.716 / 0.942 / 0.706 | 66.8% / 79.4% | 22.6% / 67.9% | 3.3% / 8.8% |
| arxiv | 87 / 589 | 0.953 | 0.813 / 0.928 / 0.889 | 73.6% / 90.8% | 66.7% / 74.7% | 0.3% / 2.9% |
| writing_prompt | 76 / 931 | 0.864 | 0.537 / 0.904 / 0.651 | 59.2% / 72.4% | 1.3% / 59.2% | 0.5% / 1.2% |
| xsum | 83 / 573 | 0.949 | 0.540 / 0.960 / 0.880 | 56.6% / 72.3% | 8.4% / 56.6% | 0.2% / 0.2% |
| yelp_review | 92 / 612 | 0.932 | 0.648 / 0.947 / 0.752 | 54.3% / 70.7% | 2.2% / 55.4% | 0.0% / 0.2% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 111 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 266 / 0 | 0.831 | 0.245 / 0.909 / 0.693 | 42.5% / 64.7% | 13.9% / 45.1% | – / – |
| adversarial_character_word_human | 0 / 101 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 236 / 0 | 0.901 | 0.543 / 0.937 / 0.697 | 53.0% / 72.0% | 19.1% / 53.0% | – / – |
| adversarial_word_human | 0 / 101 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 264 / 0 | 0.827 | 0.538 / 0.862 / 0.719 | 37.1% / 58.0% | 14.8% / 39.0% | – / – |
| none | 1279 / 2705 | 0.968 | 0.833 / 0.982 / 0.720 | 82.0% / 89.4% | 29.1% / 82.8% | 0.3% / 1.1% |
| paraphrase_back_translation_human | 0 / 105 | – | – / – / – | – / – | – / – | 0.0% / 1.0% |
| paraphrase_back_translation_llm | 233 / 0 | 0.644 | 0.502 / 0.664 / 0.630 | 13.3% / 26.2% | 3.4% / 13.7% | – / – |
| paraphrase_dipper_human | 0 / 81 | – | – / – / – | – / – | – / – | 1.2% / 11.1% |
| paraphrase_dipper_llm | 249 / 30 | 0.985 | 0.894 / 0.992 / 0.700 | 86.3% / 95.6% | 22.9% / 87.1% | 30.0% / 73.3% |
| paraphrase_polish_human | 0 / 98 | – | – / – / – | – / – | – / – | 11.2% / 23.5% |
| paraphrase_polish_llm | 268 / 0 | 0.971 | 0.708 / 0.980 / 0.790 | 75.0% / 89.6% | 26.5% / 76.5% | – / – |
| prompt_SICO | 279 / 0 | 0.936 | 0.767 / 0.961 / 0.689 | 69.2% / 83.5% | 22.6% / 69.9% | – / – |
| prompt_few_shot | 240 / 0 | 0.970 | 0.833 / 0.984 / 0.664 | 70.4% / 88.8% | 20.4% / 71.7% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 474 / 206 | 0.884 | 0.754 / 0.907 / 0.605 | 72.2% / 88.4% | 34.0% / 73.8% | 5.8% / 15.0% |
| 101-200 | 1295 / 1262 | 0.920 | 0.767 / 0.939 / 0.700 | 68.4% / 81.0% | 32.6% / 69.1% | 1.1% / 3.1% |
| 201-300 | 997 / 1362 | 0.912 | 0.647 / 0.938 / 0.718 | 63.1% / 74.8% | 15.2% / 64.1% | 0.2% / 1.1% |
| 301-400 | 547 / 481 | 0.929 | 0.640 / 0.960 / 0.765 | 61.6% / 74.8% | 1.1% / 62.9% | 0.0% / 0.0% |
| >400 | 1 / 21 | 0.777 | 0.746 / 0.933 / 0.138 | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 70 / 88 | 0.972 | 0.684 / 0.962 / 0.919 | 72.9% / 84.3% | 58.6% / 72.9% | 0.0% / 4.5% |
| Data_Mixing/llm_centered_mixing | 71 / 87 | 0.857 | 0.713 / 0.924 / 0.622 | 42.3% / 56.3% | 12.7% / 42.3% | 0.0% / 1.1% |
| Data_Mixing/multi_llm_mixing | 81 / 64 | 0.977 | 0.816 / 0.991 / 0.631 | 81.5% / 91.4% | 23.5% / 85.2% | 0.0% / 0.0% |
| Data_Mixing_Human/data_mixing_attacks | 86 / 75 | 0.992 | 0.907 / 0.997 / 0.887 | 91.9% / 96.5% | 61.6% / 91.9% | 0.0% / 0.0% |
| Data_Mixing_Human/human_centered_mixing | 93 / 67 | 0.973 | 0.805 / 0.989 / 0.730 | 84.9% / 90.3% | 24.7% / 87.1% | 1.5% / 3.0% |
| Data_Mixing_Human/multi_human_mixing | 67 / 76 | 0.986 | 0.842 / 0.995 / 0.671 | 88.1% / 94.0% | 25.4% / 89.6% | 0.0% / 0.0% |
| Direct_Prompt/direct_prompt | 76 / 74 | 0.977 | 0.815 / 0.989 / 0.784 | 88.2% / 92.1% | 32.9% / 89.5% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_arxiv | 87 / 72 | 0.981 | 0.623 / 0.961 / 0.966 | 73.6% / 90.8% | 66.7% / 74.7% | 0.0% / 1.4% |
| Multi_Domain/multi_domains_writing_prompt | 76 / 77 | 0.842 | 0.545 / 0.880 / 0.582 | 59.2% / 72.4% | 1.3% / 59.2% | 1.3% / 1.3% |
| Multi_Domain/multi_domains_xsum | 83 / 92 | 0.921 | 0.675 / 0.945 / 0.733 | 56.6% / 72.3% | 8.4% / 56.6% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_yelp_review | 92 / 79 | 0.882 | 0.668 / 0.918 / 0.594 | 54.3% / 70.7% | 2.2% / 55.4% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_ChatGPT | 79 / 96 | 0.899 | 0.617 / 0.909 / 0.695 | 75.9% / 83.5% | 22.8% / 78.5% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Claude-instant | 82 / 92 | 0.773 | 0.448 / 0.826 / 0.689 | 29.3% / 47.6% | 9.8% / 29.3% | 0.0% / 2.2% |
| Multi_LLM/multi_llms_Google-PaLM | 79 / 71 | 0.899 | 0.635 / 0.920 / 0.707 | 59.5% / 75.9% | 20.3% / 60.8% | 1.4% / 1.4% |
| Multi_LLM/multi_llms_Llama-2-70b | 84 / 81 | 0.948 | 0.825 / 0.969 / 0.689 | 75.0% / 85.7% | 27.4% / 77.4% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 78 / 85 | 0.887 | 0.698 / 0.897 / 0.729 | 67.9% / 76.9% | 21.8% / 67.9% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 83 / 101 | 0.587 | 0.416 / 0.634 / 0.622 | 8.4% / 20.5% | 2.4% / 8.4% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 95 / 71 | 0.983 | 0.884 / 0.992 / 0.686 | 82.1% / 93.7% | 25.3% / 82.1% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_polish_llm | 77 / 60 | 0.982 | 0.726 / 0.987 / 0.834 | 87.0% / 96.1% | 39.0% / 88.3% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 78 / 78 | 0.970 | 0.869 / 0.986 / 0.700 | 80.8% / 85.9% | 26.9% / 80.8% | 15.4% / 38.5% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 76 / 83 | 0.970 | 0.840 / 0.987 / 0.718 | 86.8% / 90.8% | 23.7% / 86.8% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 62 / 81 | 0.967 | 0.838 / 0.983 / 0.722 | 83.9% / 90.3% | 33.9% / 83.9% | 1.2% / 11.1% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 87 / 72 | 0.981 | 0.808 / 0.990 / 0.734 | 82.8% / 93.1% | 32.2% / 82.8% | 11.1% / 22.2% |
| Perturbation_Attacks/perturbation_attacks_llm | 82 / 91 | 0.892 | 0.453 / 0.928 / 0.706 | 52.4% / 74.4% | 20.7% / 57.3% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_character_llm | 81 / 73 | 0.853 | 0.237 / 0.924 / 0.725 | 46.9% / 69.1% | 17.3% / 46.9% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_sent_llm | 81 / 86 | 0.890 | 0.551 / 0.926 / 0.695 | 54.3% / 70.4% | 19.8% / 54.3% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_word_llm | 73 / 83 | 0.840 | 0.575 / 0.880 / 0.719 | 43.8% / 64.4% | 20.5% / 46.6% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 79 / 75 | 0.960 | 0.813 / 0.976 / 0.747 | 83.5% / 88.6% | 32.9% / 83.5% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 82 / 86 | 0.971 | 0.844 / 0.981 / 0.713 | 89.0% / 95.1% | 31.7% / 89.0% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 60 / 83 | 0.984 | 0.846 / 0.992 / 0.786 | 83.3% / 93.3% | 35.0% / 83.3% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 95 / 69 | 0.970 | 0.870 / 0.978 / 0.738 | 85.3% / 89.5% | 28.4% / 85.3% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 76 / 76 | 0.955 | 0.780 / 0.971 / 0.724 | 80.3% / 86.8% | 28.9% / 80.3% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_attacks_llm | 75 / 93 | 0.959 | 0.751 / 0.976 / 0.669 | 72.0% / 88.0% | 18.7% / 72.0% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_few_shot_llm | 61 / 80 | 0.985 | 0.812 / 0.991 / 0.699 | 75.4% / 93.4% | 27.9% / 77.0% | 0.0% / 1.2% |
| Varying_Length/cross_length_100 | 33 / 35 | 0.934 | 0.704 / 0.958 / 0.776 | 54.5% / 66.7% | 15.2% / 57.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_120 | 42 / 26 | 0.901 | 0.643 / 0.938 / 0.770 | 54.8% / 71.4% | 9.5% / 54.8% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 37 / 27 | 0.837 | 0.695 / 0.858 / 0.670 | 43.2% / 62.2% | 2.7% / 45.9% | 0.0% / 0.0% |
| Varying_Length/cross_length_160 | 27 / 30 | 0.889 | 0.651 / 0.861 / 0.682 | 37.0% / 55.6% | 0.0% / 37.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_180 | 42 / 28 | 0.920 | 0.728 / 0.951 / 0.618 | 45.2% / 71.4% | 4.8% / 47.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 30 / 40 | 0.976 | 0.736 / 0.971 / 0.930 | 53.3% / 90.0% | 30.0% / 53.3% | 12.5% / 22.5% |
| Varying_Length/cross_length_200 | 39 / 31 | 0.830 | 0.705 / 0.868 / 0.546 | 48.7% / 59.0% | 0.0% / 51.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 38 / 45 | 0.848 | 0.644 / 0.884 / 0.609 | 47.4% / 57.9% | 2.6% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 32 / 41 | 0.918 | 0.703 / 0.953 / 0.577 | 65.6% / 78.1% | 6.2% / 65.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_260 | 26 / 35 | 0.815 | 0.611 / 0.873 / 0.565 | 50.0% / 57.7% | 3.8% / 53.8% | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 36 / 23 | 0.822 | 0.680 / 0.865 / 0.502 | 30.6% / 63.9% | 2.8% / 33.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_300 | 32 / 42 | 0.807 | 0.686 / 0.877 / 0.461 | 40.6% / 62.5% | 0.0% / 40.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_320 | 34 / 27 | 0.837 | 0.758 / 0.911 / 0.445 | 52.9% / 67.6% | 2.9% / 52.9% | 0.0% / 0.0% |
| Varying_Length/cross_length_340 | 31 / 40 | 0.924 | 0.750 / 0.956 / 0.506 | 48.4% / 83.9% | 0.0% / 54.8% | 0.0% / 0.0% |
| Varying_Length/cross_length_360 | 49 / 46 | 0.821 | 0.734 / 0.906 / 0.486 | 57.1% / 69.4% | 6.1% / 59.2% | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 35 / 38 | 0.972 | 0.545 / 0.983 / 0.866 | 54.3% / 85.7% | 14.3% / 57.1% | 0.0% / 21.1% |
| Varying_Length/cross_length_60 | 36 / 23 | 0.970 | 0.670 / 0.983 / 0.840 | 63.9% / 88.9% | 11.1% / 66.7% | 0.0% / 0.0% |
| Varying_Length/cross_length_80 | 28 / 38 | 0.951 | 0.767 / 0.965 / 0.811 | 60.7% / 78.6% | 21.4% / 60.7% | 0.0% / 0.0% |

### all (3324 AI, 2706 clean human, 627 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.909 | 0.852 | 66.3% | 79.2% | – |
| p_lm_features_gpt2 | 0.723 | 0.683 | 19.8% | 33.9% | – |
| p_modernbert | 0.931 | 0.869 | 69.5% | 80.5% | – |
| p_classical_tfidf | 0.703 | 0.698 | 14.5% | 24.8% | – |

Fused at **our** thresholds: 1 % → TPR 22.6%, human FPR 0.3% (attacked humans 3.3%); 5 % → TPR 67.3%, human FPR 1.1% (attacked 8.8%), F1 0.793.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 821 exact, 891 exact-or-near of 6666 texts; by split {'test': 410, 'adversarial': 211, 'unseen_gen': 159, 'unseen_domain': 78, 'calib_ood': 24, 'train': 8, 'calib': 1}; 33 excluded from `independent`.


### independent (3346 AI, 3285 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.911 | 0.856 | 14.9% | 74.6% | – |
| p_lm_features_gpt2 | 0.608 | 0.671 | 1.7% | 8.1% | – |
| p_modernbert | 0.939 | 0.865 | 62.8% | 77.9% | – |
| p_classical_tfidf | 0.594 | 0.681 | 3.6% | 8.6% | – |

Fused at **our** thresholds: 1 % → TPR 23.0%, human FPR 1.6% (attacked humans –); 5 % → TPR 76.0%, human FPR 5.5% (attacked –), F1 0.838.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 103 / 0 | 0.919 | 0.636 / 0.953 / 0.424 | 8.7% / 73.8% | 11.7% / 77.7% | – / – |
| 30B | 98 / 0 | 0.926 | 0.644 / 0.956 / 0.500 | 10.2% / 77.6% | 19.4% / 78.6% | – / – |
| 65B | 98 / 0 | 0.878 | 0.647 / 0.919 / 0.453 | 11.2% / 53.1% | 16.3% / 57.1% | – / – |
| 7B | 99 / 0 | 0.948 | 0.654 / 0.975 / 0.479 | 11.1% / 78.8% | 19.2% / 80.8% | – / – |
| GLM130B | 98 / 0 | 0.940 | 0.677 / 0.969 / 0.477 | 9.2% / 85.7% | 13.3% / 85.7% | – / – |
| bloom_7b | 99 / 0 | 0.963 | 0.520 / 0.986 / 0.627 | 16.2% / 93.9% | 26.3% / 93.9% | – / – |
| flan_t5_base | 108 / 0 | 0.861 | 0.516 / 0.893 / 0.663 | 10.2% / 42.6% | 13.9% / 47.2% | – / – |
| flan_t5_large | 90 / 0 | 0.861 | 0.564 / 0.886 / 0.673 | 12.2% / 48.9% | 16.7% / 51.1% | – / – |
| flan_t5_small | 94 / 0 | 0.860 | 0.527 / 0.883 / 0.708 | 14.9% / 44.7% | 17.0% / 48.9% | – / – |
| flan_t5_xl | 95 / 0 | 0.880 | 0.335 / 0.913 / 0.666 | 7.4% / 53.7% | 13.7% / 55.8% | – / – |
| flan_t5_xxl | 101 / 0 | 0.893 | 0.576 / 0.914 / 0.692 | 14.9% / 66.3% | 28.7% / 67.3% | – / – |
| gpt-3.5-trubo | 235 / 0 | 0.969 | 0.787 / 0.990 / 0.603 | 21.3% / 94.9% | 33.2% / 95.3% | – / – |
| gpt4 | 89 / 0 | 0.953 | 0.726 / 0.979 / 0.585 | 12.4% / 91.0% | 22.5% / 92.1% | – / – |
| gpt4_para | 102 / 0 | 0.785 | 0.556 / 0.837 / 0.526 | 2.9% / 48.0% | 7.8% / 49.0% | – / – |
| gpt_j | 76 / 0 | 0.972 | 0.498 / 0.997 / 0.604 | 17.1% / 98.7% | 23.7% / 98.7% | – / – |
| gpt_neox | 78 / 0 | 0.979 | 0.162 / 0.998 / 0.721 | 23.1% / 97.4% | 37.2% / 98.7% | – / – |
| human | 0 / 3285 | – | – / – / – | – / – | – / – | 1.6% / 5.5% |
| human_para | 110 / 0 | 0.455 | 0.496 / 0.544 / 0.364 | 0.0% / 9.1% | 0.9% / 9.1% | – / – |
| opt_1.3b | 85 / 0 | 0.946 | 0.620 / 0.975 / 0.559 | 15.3% / 82.4% | 18.8% / 84.7% | – / – |
| opt_125m | 94 / 0 | 0.929 | 0.676 / 0.953 / 0.539 | 11.7% / 72.3% | 21.3% / 76.6% | – / – |
| opt_13b | 87 / 0 | 0.970 | 0.247 / 0.989 / 0.746 | 28.7% / 92.0% | 41.4% / 92.0% | – / – |
| opt_2.7b | 96 / 0 | 0.956 | 0.509 / 0.977 / 0.630 | 18.8% / 91.7% | 22.9% / 93.8% | – / – |
| opt_30b | 112 / 0 | 0.966 | 0.405 / 0.987 / 0.680 | 20.5% / 92.9% | 31.2% / 92.9% | – / – |
| opt_350m | 96 / 0 | 0.962 | 0.634 / 0.982 / 0.687 | 25.0% / 88.5% | 34.4% / 90.6% | – / – |
| opt_6.7b | 103 / 0 | 0.924 | 0.556 / 0.958 / 0.564 | 16.5% / 74.8% | 22.3% / 76.7% | – / – |
| opt_iml_30b | 106 / 0 | 0.940 | 0.520 / 0.970 / 0.635 | 17.0% / 84.9% | 30.2% / 84.9% | – / – |
| opt_iml_max_1.3b | 106 / 0 | 0.911 | 0.645 / 0.943 / 0.580 | 13.2% / 72.6% | 23.6% / 73.6% | – / – |
| t0_11b | 97 / 0 | 0.902 | 0.502 / 0.924 / 0.729 | 19.6% / 68.0% | 26.8% / 68.0% | – / – |
| t0_3b | 106 / 0 | 0.918 | 0.589 / 0.931 / 0.691 | 8.5% / 65.1% | 20.8% / 66.0% | – / – |
| text-davinci-002 | 243 / 0 | 0.927 | 0.863 / 0.952 / 0.574 | 18.9% / 79.0% | 28.0% / 79.8% | – / – |
| text-davinci-003 | 242 / 0 | 0.953 | 0.858 / 0.975 / 0.564 | 17.8% / 85.1% | 26.9% / 86.0% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| cmv | 270 / 283 | 0.990 | 0.676 / 0.994 / 0.831 | 8.1% / 81.5% | 18.5% / 83.7% | 0.4% / 0.7% |
| cnn | 82 / 20 | 0.520 | 0.576 / 0.635 / 0.296 | 0.0% / 25.6% | 2.4% / 25.6% | 0.0% / 0.0% |
| dialogsum | 76 / 17 | 0.855 | 0.762 / 0.908 / 0.531 | 7.9% / 61.8% | 14.5% / 63.2% | 5.9% / 35.3% |
| eli5 | 337 / 329 | 0.954 | 0.665 / 0.967 / 0.691 | 15.7% / 72.7% | 30.0% / 75.1% | 0.3% / 3.0% |
| hswag | 325 / 361 | 0.891 | 0.624 / 0.938 / 0.375 | 33.5% / 89.8% | 50.5% / 89.8% | 6.4% / 20.8% |
| imdb | 75 / 21 | 0.705 | 0.408 / 0.765 / 0.461 | 0.0% / 52.0% | 1.3% / 52.0% | 0.0% / 4.8% |
| pubmed | 68 / 15 | 0.800 | 0.590 / 0.793 / 0.683 | 11.8% / 48.5% | 22.1% / 50.0% | 6.7% / 6.7% |
| roct | 334 / 396 | 0.948 | 0.418 / 0.955 / 0.371 | 0.9% / 80.8% | 3.6% / 81.7% | 0.0% / 1.5% |
| sci_gen | 258 / 273 | 0.981 | 0.651 / 0.989 / 0.762 | 68.6% / 96.5% | 79.8% / 96.5% | 2.6% / 7.0% |
| squad | 279 / 292 | 0.944 | 0.580 / 0.962 / 0.597 | 10.4% / 72.8% | 17.2% / 74.6% | 1.0% / 4.8% |
| tldr | 262 / 283 | 0.919 | 0.610 / 0.960 / 0.578 | 28.2% / 90.1% | 42.7% / 90.5% | 5.3% / 14.8% |
| wp | 338 / 358 | 0.995 | 0.738 / 0.997 / 0.838 | 2.4% / 75.1% | 5.3% / 76.3% | 0.0% / 0.3% |
| xsum | 361 / 356 | 0.976 | 0.584 / 0.980 / 0.756 | 2.8% / 70.6% | 7.5% / 73.1% | 0.3% / 0.8% |
| yelp | 281 / 281 | 0.915 | 0.628 / 0.952 / 0.557 | 0.0% / 46.6% | 1.1% / 49.8% | 0.0% / 0.4% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 3134 / 3285 | 0.931 | 0.613 / 0.956 / 0.604 | 15.8% / 77.7% | 24.3% / 79.2% | 1.6% / 5.5% |
| paraphrase_gpt35 | 212 / 0 | 0.614 | 0.525 / 0.685 / 0.442 | 1.4% / 27.8% | 4.2% / 28.3% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 1419 / 1465 | 0.828 | 0.535 / 0.864 / 0.507 | 14.0% / 64.3% | 23.8% / 66.0% | 3.1% / 10.6% |
| 101-200 | 686 / 803 | 0.951 | 0.733 / 0.970 / 0.608 | 20.0% / 84.7% | 28.1% / 85.4% | 0.7% / 2.7% |
| 201-300 | 392 / 352 | 0.957 | 0.760 / 0.976 / 0.675 | 13.8% / 83.4% | 19.4% / 84.9% | 0.6% / 0.9% |
| 301-400 | 242 / 206 | 0.972 | 0.702 / 0.985 / 0.768 | 14.0% / 80.6% | 19.4% / 81.0% | 0.0% / 0.0% |
| >400 | 607 / 459 | 0.982 | 0.729 / 0.987 / 0.818 | 12.4% / 79.1% | 19.1% / 80.9% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 73 | – | – / – / – | – / – | – / – | 2.7% / 11.0% |
| ood_gpt4: | 89 / 0 | 0.953 | 0.726 / 0.979 / 0.585 | 12.4% / 91.0% | 22.5% / 92.1% | – / – |
| ood_gpt4_para: | 212 / 0 | 0.614 | 0.525 / 0.685 / 0.442 | 1.4% / 27.8% | 4.2% / 28.3% | – / – |
| test | 0 / 3212 | – | – / – / – | – / – | – / – | 1.6% / 5.4% |
| test:continuation | 2608 / 0 | 0.924 | 0.569 / 0.950 / 0.612 | 15.7% / 74.5% | 23.3% / 76.2% | – / – |
| test:specified | 228 / 0 | 0.971 | 0.854 / 0.989 / 0.568 | 13.6% / 94.7% | 28.5% / 95.2% | – / – |
| test:topical | 209 / 0 | 0.968 | 0.852 / 0.989 / 0.550 | 21.5% / 93.3% | 32.5% / 94.3% | – / – |

### all (3346 AI, 3318 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.911 | 0.856 | 15.1% | 74.6% | – |
| p_lm_features_gpt2 | 0.608 | 0.669 | 1.7% | 8.2% | – |
| p_modernbert | 0.939 | 0.865 | 62.8% | 77.9% | – |
| p_classical_tfidf | 0.595 | 0.679 | 3.6% | 8.6% | – |

Fused at **our** thresholds: 1 % → TPR 23.0%, human FPR 1.6% (attacked humans –); 5 % → TPR 76.0%, human FPR 5.5% (attacked –), F1 0.838.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 2446 exact, 2989 exact-or-near of 6666 texts; by split {'test': 1958, 'adversarial': 987, 'train': 25, 'calib': 17, 'unseen_domain': 1, 'unseen_gen': 1}; 42 excluded from `independent`.


### independent (4937 AI, 169 clean human, 1492 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.990 | 0.979 | 82.9% | 98.4% | 82.9% / 98.4% |
| p_lm_features_gpt2 | 0.740 | 0.856 | 32.8% | 51.7% | 32.8% / 51.7% |
| p_modernbert | 0.994 | 0.978 | 94.8% | 98.2% | 94.8% / 98.2% |
| p_classical_tfidf | 0.936 | 0.919 | 68.9% | 81.1% | 68.9% / 81.1% |

Fused at **our** thresholds: 1 % → TPR 94.4%, human FPR 3.0% (attacked humans 3.3%); 5 % → TPR 98.4%, human FPR 5.3% (attacked 9.0%), F1 0.978.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| gpt2 | 798 / 0 | 0.987 | 0.798 / 0.994 / 0.864 | 69.4% / 97.7% | 89.1% / 97.7% | – / – |
| human | 0 / 1661 | – | – / – / – | – / – | – / – | 3.3% / 8.7% |
| llama-chat | 855 / 0 | 0.999 | 0.885 / 0.999 / 0.988 | 96.0% / 99.6% | 99.4% / 99.6% | – / – |
| mistral | 865 / 0 | 0.982 | 0.591 / 0.992 / 0.884 | 66.4% / 97.5% | 90.2% / 97.5% | – / – |
| mistral-chat | 806 / 0 | 0.995 | 0.876 / 0.995 / 0.971 | 91.9% / 98.4% | 96.5% / 98.5% | – / – |
| mpt | 790 / 0 | 0.988 | 0.538 / 0.994 / 0.920 | 79.1% / 97.8% | 93.5% / 97.8% | – / – |
| mpt-chat | 823 / 0 | 0.997 | 0.703 / 0.998 / 0.975 | 94.4% / 99.1% | 97.4% / 99.1% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 4937 / 1661 | 0.991 | 0.732 / 0.995 / 0.934 | 82.9% / 98.4% | 94.4% / 98.4% | 3.3% / 8.7% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 450 / 140 | 0.996 | 0.725 / 0.999 / 0.946 | 85.8% / 99.8% | 96.4% / 99.8% | 1.4% / 6.4% |
| article_deletion | 442 / 150 | 0.996 | 0.703 / 0.999 / 0.957 | 86.9% / 99.8% | 98.0% / 99.8% | 0.7% / 1.3% |
| homoglyph | 466 / 148 | 0.996 | 0.756 / 0.999 / 0.952 | 86.7% / 99.4% | 97.0% / 99.4% | 3.4% / 10.1% |
| insert_paragraphs | 455 / 157 | 0.997 | 0.736 / 0.999 / 0.959 | 88.8% / 99.8% | 96.3% / 99.8% | 2.5% / 7.6% |
| none | 549 / 169 | 0.993 | 0.783 / 0.997 / 0.948 | 85.2% / 98.9% | 96.7% / 98.9% | 3.0% / 5.3% |
| number | 419 / 142 | 0.996 | 0.709 / 0.998 / 0.955 | 87.4% / 99.5% | 97.1% / 99.5% | 1.4% / 6.3% |
| paraphrase | 416 / 156 | 0.948 | 0.852 / 0.965 / 0.761 | 51.9% / 88.0% | 72.6% / 88.2% | 17.9% / 41.7% |
| perplexity_misspelling | 419 / 143 | 0.996 | 0.705 / 0.998 / 0.957 | 87.1% / 99.5% | 97.1% / 99.5% | 1.4% / 2.8% |
| synonym | 467 / 142 | 0.993 | 0.658 / 0.996 / 0.915 | 76.9% / 98.7% | 92.5% / 98.7% | 0.0% / 1.4% |
| upper_lower | 428 / 164 | 0.995 | 0.645 / 0.996 / 0.951 | 85.5% / 98.8% | 95.1% / 98.8% | 0.6% / 2.4% |
| whitespace | 426 / 150 | 0.997 | 0.774 / 0.999 / 0.961 | 87.8% / 99.3% | 97.9% / 99.3% | 2.7% / 8.7% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 836 / 23 | 0.993 | 0.718 / 0.995 / 0.949 | 84.4% / 98.1% | 93.5% / 98.1% | 0.0% / 0.0% |
| 101-200 | 1586 / 1218 | 0.989 | 0.710 / 0.993 / 0.940 | 83.5% / 98.0% | 94.8% / 98.0% | 3.9% / 10.1% |
| 201-300 | 1028 / 416 | 0.993 | 0.734 / 0.996 / 0.946 | 82.6% / 97.8% | 94.1% / 97.8% | 1.7% / 5.0% |
| 301-400 | 1120 / 4 | 0.991 | 0.760 / 0.997 / 0.911 | 81.8% / 99.2% | 94.1% / 99.2% | 0.0% / 0.0% |
| >400 | 367 / 0 | 0.995 | 0.798 / 1.000 / 0.917 | 80.7% / 100.0% | 96.5% / 100.0% | – / – |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 1661 | – | – / – / – | – / – | – / – | 3.3% / 8.7% |
| greedy | 2439 / 0 | 0.997 | 0.971 / 0.999 / 0.952 | 90.5% / 99.9% | 98.1% / 99.9% | – / – |
| greedy+rep | 62 / 0 | 0.998 | 0.932 / 0.999 / 0.973 | 90.3% / 100.0% | 100.0% / 100.0% | – / – |
| sampling | 50 / 0 | 0.952 | 0.852 / 0.971 / 0.844 | 66.0% / 90.0% | 76.0% / 90.0% | – / – |
| sampling+rep | 2386 / 0 | 0.986 | 0.480 / 0.991 / 0.916 | 75.3% / 96.9% | 90.9% / 97.0% | – / – |

### all (4974 AI, 170 clean human, 1496 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.990 | 0.980 | 83.0% | 98.4% | 83.0% / 98.4% |
| p_lm_features_gpt2 | 0.741 | 0.857 | 32.9% | 51.8% | 32.9% / 51.8% |
| p_modernbert | 0.994 | 0.978 | 94.8% | 98.2% | 94.8% / 98.2% |
| p_classical_tfidf | 0.936 | 0.919 | 69.0% | 81.2% | 69.0% / 81.2% |

Fused at **our** thresholds: 1 % → TPR 94.4%, human FPR 2.9% (attacked humans 3.3%); 5 % → TPR 98.4%, human FPR 5.3% (attacked 9.2%), F1 0.978.

