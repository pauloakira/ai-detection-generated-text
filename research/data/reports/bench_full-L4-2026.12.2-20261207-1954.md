# Benchmark results: calibration 2026.12.2

Run `full-L4-2026.12.2-20261207-1954` (full), 2026-12-07T23:01:01+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 232 exact-or-near of 84676 texts; by split {'train': 108, 'adversarial': 57, 'calib': 35, 'test': 18, 'unseen_domain': 6, 'unseen_gen': 4, 'calib_ood': 4}; 147 excluded from `independent`.


### independent (42196 AI, 34195 clean human, 8060 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.913 | 0.852 | 67.7% | 79.1% | – |
| p_lm_features_gpt2 | 0.723 | 0.685 | 19.1% | 33.3% | – |
| p_modernbert | 0.933 | 0.867 | 69.9% | 81.0% | – |
| p_classical_tfidf | 0.704 | 0.698 | 15.4% | 24.2% | – |

Fused at **our** thresholds: 1 % → TPR 22.5%, human FPR 0.2% (attacked humans 2.6%); 5 % → TPR 66.9%, human FPR 0.9% (attacked 8.6%), F1 0.790.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 8057 / 0 | 0.875 | 0.669 / 0.911 / 0.635 | 51.3% / 67.8% | 7.6% / 49.9% | – / – |
| ChatGPT | 8566 / 0 | 0.959 | 0.700 / 0.966 / 0.762 | 83.6% / 90.3% | 30.4% / 83.2% | – / – |
| Claude-instant | 8531 / 0 | 0.849 | 0.539 / 0.883 / 0.703 | 43.7% / 60.8% | 16.8% / 42.6% | – / – |
| Google-PaLM | 8550 / 0 | 0.957 | 0.785 / 0.972 / 0.730 | 78.0% / 87.5% | 27.5% / 77.4% | – / – |
| Llama-2-70b | 8492 / 0 | 0.961 | 0.850 / 0.975 / 0.701 | 81.0% / 88.4% | 29.5% / 80.2% | – / – |
| human | 0 / 42255 | – | – / – / – | – / – | – / – | 0.6% / 2.3% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 38174 / 8060 | 0.922 | 0.714 / 0.943 / 0.707 | 68.0% / 79.3% | 22.5% / 67.2% | 2.6% / 8.6% |
| arxiv | 999 / 7522 | 0.964 | 0.838 / 0.936 / 0.916 | 78.9% / 91.9% | 69.0% / 78.6% | 0.3% / 1.8% |
| writing_prompt | 1008 / 11755 | 0.884 | 0.557 / 0.924 / 0.644 | 60.8% / 71.7% | 4.5% / 60.1% | 0.3% / 1.1% |
| xsum | 1007 / 7193 | 0.936 | 0.565 / 0.939 / 0.863 | 61.5% / 73.2% | 13.3% / 60.8% | 0.1% / 0.3% |
| yelp_review | 1008 / 7725 | 0.918 | 0.710 / 0.938 / 0.699 | 58.4% / 70.1% | 3.1% / 57.3% | 0.0% / 0.1% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 1343 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 3255 / 0 | 0.848 | 0.274 / 0.920 / 0.690 | 45.3% / 66.2% | 15.8% / 43.9% | – / – |
| adversarial_character_word_human | 0 / 1344 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 3253 / 0 | 0.904 | 0.559 / 0.937 / 0.701 | 58.1% / 75.5% | 19.0% / 56.6% | – / – |
| adversarial_word_human | 0 / 1344 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 3260 / 0 | 0.855 | 0.543 / 0.880 / 0.717 | 43.5% / 60.7% | 14.4% / 42.5% | – / – |
| none | 15985 / 34195 | 0.971 | 0.824 / 0.983 / 0.729 | 82.4% / 89.9% | 28.8% / 81.7% | 0.2% / 0.9% |
| paraphrase_back_translation_human | 0 / 1343 | – | – / – / – | – / – | – / – | 0.0% / 0.2% |
| paraphrase_back_translation_llm | 3138 / 0 | 0.653 | 0.507 / 0.686 / 0.625 | 13.6% / 24.9% | 4.8% / 13.3% | – / – |
| paraphrase_dipper_human | 0 / 1006 | – | – / – / – | – / – | – / – | 1.5% / 8.5% |
| paraphrase_dipper_llm | 3103 / 336 | 0.978 | 0.902 / 0.988 / 0.689 | 84.0% / 92.0% | 22.1% / 83.1% | 25.6% / 85.4% |
| paraphrase_polish_human | 0 / 1344 | – | – / – / – | – / – | – / – | 8.0% / 23.4% |
| paraphrase_polish_llm | 3262 / 0 | 0.974 | 0.725 / 0.982 / 0.764 | 78.3% / 90.2% | 27.1% / 77.3% | – / – |
| prompt_SICO | 3455 / 0 | 0.929 | 0.767 / 0.955 / 0.673 | 71.1% / 81.7% | 23.9% / 70.4% | – / – |
| prompt_few_shot | 3485 / 0 | 0.965 | 0.816 / 0.977 / 0.691 | 73.9% / 86.5% | 21.6% / 73.0% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 6038 / 2578 | 0.876 | 0.730 / 0.893 / 0.606 | 69.8% / 85.8% | 33.4% / 68.9% | 4.4% / 11.4% |
| 101-200 | 16563 / 16702 | 0.922 | 0.770 / 0.940 / 0.694 | 70.0% / 81.0% | 32.2% / 69.3% | 0.7% / 2.6% |
| 201-300 | 12700 / 16660 | 0.926 | 0.657 / 0.947 / 0.738 | 67.2% / 76.9% | 15.9% / 66.5% | 0.2% / 1.4% |
| 301-400 | 6893 / 6079 | 0.929 | 0.638 / 0.956 / 0.758 | 61.3% / 72.6% | 2.0% / 59.8% | 0.0% / 0.7% |
| >400 | 2 / 236 | 0.762 | 0.971 / 0.824 / 0.236 | 0.0% / 0.0% | 0.0% / 0.0% | 0.4% / 0.4% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 999 / 1008 | 0.974 | 0.627 / 0.965 / 0.916 | 70.4% / 88.2% | 51.2% / 69.5% | 0.1% / 1.5% |
| Data_Mixing/llm_centered_mixing | 1000 / 1008 | 0.895 | 0.739 / 0.931 / 0.686 | 48.6% / 68.5% | 16.2% / 48.0% | 0.0% / 0.3% |
| Data_Mixing/multi_llm_mixing | 996 / 1007 | 0.976 | 0.824 / 0.987 / 0.714 | 84.6% / 91.4% | 28.9% / 83.8% | 0.0% / 0.3% |
| Data_Mixing_Human/data_mixing_attacks | 993 / 1008 | 0.990 | 0.876 / 0.993 / 0.858 | 90.3% / 95.3% | 53.2% / 89.8% | 0.5% / 1.7% |
| Data_Mixing_Human/human_centered_mixing | 1003 / 1007 | 0.978 | 0.827 / 0.987 / 0.731 | 85.9% / 91.7% | 28.7% / 85.3% | 0.5% / 1.5% |
| Data_Mixing_Human/multi_human_mixing | 996 / 1007 | 0.976 | 0.824 / 0.987 / 0.714 | 84.6% / 91.4% | 28.9% / 83.8% | 0.0% / 0.3% |
| Direct_Prompt/direct_prompt | 1003 / 1008 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 0.0% / 0.3% |
| Multi_Domain/multi_domains_arxiv | 999 / 999 | 0.985 | 0.631 / 0.966 / 0.974 | 78.9% / 91.9% | 69.0% / 78.6% | 0.2% / 1.0% |
| Multi_Domain/multi_domains_writing_prompt | 1008 / 998 | 0.863 | 0.560 / 0.908 / 0.577 | 60.8% / 71.7% | 4.5% / 60.1% | 0.2% / 0.5% |
| Multi_Domain/multi_domains_xsum | 1007 / 1000 | 0.912 | 0.720 / 0.931 / 0.714 | 61.5% / 73.2% | 13.3% / 60.8% | 0.0% / 0.1% |
| Multi_Domain/multi_domains_yelp_review | 1008 / 1000 | 0.870 | 0.723 / 0.908 / 0.553 | 58.4% / 70.1% | 3.1% / 57.3% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_ChatGPT | 1006 / 1000 | 0.932 | 0.626 / 0.942 / 0.736 | 77.1% / 86.1% | 25.4% / 76.9% | 0.0% / 0.2% |
| Multi_LLM/multi_llms_Claude-instant | 1008 / 999 | 0.792 | 0.460 / 0.834 / 0.690 | 35.2% / 51.7% | 12.6% / 34.2% | 0.0% / 0.5% |
| Multi_LLM/multi_llms_Google-PaLM | 1007 / 997 | 0.942 | 0.732 / 0.963 / 0.712 | 70.7% / 83.8% | 24.6% / 69.7% | 0.1% / 0.4% |
| Multi_LLM/multi_llms_Llama-2-70b | 1002 / 1000 | 0.940 | 0.798 / 0.960 / 0.677 | 73.0% / 81.9% | 24.9% / 71.8% | 0.0% / 0.2% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 1008 / 1008 | 0.871 | 0.712 / 0.885 / 0.709 | 60.6% / 69.9% | 20.8% / 59.9% | 0.0% / 0.3% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 1007 / 1008 | 0.655 | 0.492 / 0.682 / 0.646 | 13.6% / 24.0% | 6.1% / 13.1% | 0.0% / 0.3% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 1006 / 1008 | 0.979 | 0.896 / 0.989 / 0.696 | 85.3% / 92.6% | 25.8% / 84.4% | 0.0% / 0.3% |
| Paraphrase_Attacks/paraphrase_polish_llm | 1008 / 1008 | 0.981 | 0.729 / 0.985 / 0.792 | 83.7% / 92.0% | 31.8% / 83.0% | 0.0% / 0.3% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 1003 / 1008 | 0.978 | 0.833 / 0.987 / 0.728 | 85.4% / 92.2% | 29.3% / 84.9% | 10.8% / 35.7% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 1003 / 1007 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 0.0% / 0.2% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 1003 / 1006 | 0.977 | 0.826 / 0.987 / 0.731 | 85.8% / 91.6% | 28.8% / 85.2% | 1.5% / 8.5% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 1003 / 1008 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 8.3% / 24.0% |
| Perturbation_Attacks/perturbation_attacks_llm | 1004 / 1008 | 0.877 | 0.456 / 0.921 / 0.715 | 52.5% / 69.3% | 19.4% / 51.3% | 0.0% / 0.3% |
| Perturbation_Attacks/perturbation_character_llm | 1005 / 1008 | 0.860 | 0.272 / 0.924 / 0.704 | 50.0% / 70.0% | 18.8% / 48.4% | 0.0% / 0.3% |
| Perturbation_Attacks/perturbation_sent_llm | 1002 / 1008 | 0.911 | 0.555 / 0.942 / 0.716 | 61.7% / 78.0% | 22.3% / 60.6% | 0.0% / 0.3% |
| Perturbation_Attacks/perturbation_word_llm | 1006 / 1008 | 0.869 | 0.546 / 0.893 / 0.731 | 47.1% / 63.4% | 17.0% / 46.0% | 0.0% / 0.3% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 1003 / 1007 | 0.978 | 0.832 / 0.987 / 0.729 | 85.3% / 92.2% | 29.3% / 84.9% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 1003 / 1008 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 1003 / 1008 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 1003 / 1008 | 0.977 | 0.826 / 0.987 / 0.731 | 85.7% / 91.7% | 28.8% / 85.1% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 1007 / 1008 | 0.935 | 0.763 / 0.961 / 0.688 | 76.7% / 84.8% | 28.5% / 76.1% | 0.0% / 0.3% |
| Prompt_Attacks/prompt_attacks_llm | 1022 / 1008 | 0.950 | 0.780 / 0.969 / 0.697 | 77.0% / 86.2% | 26.2% / 76.5% | 0.0% / 0.3% |
| Prompt_Attacks/prompt_few_shot_llm | 1005 / 1008 | 0.965 | 0.810 / 0.977 / 0.703 | 75.8% / 86.7% | 24.7% / 75.2% | 0.0% / 0.3% |
| Varying_Length/cross_length_100 | 448 / 448 | 0.911 | 0.683 / 0.935 / 0.734 | 50.4% / 67.4% | 8.5% / 48.9% | 0.0% / 1.6% |
| Varying_Length/cross_length_120 | 448 / 450 | 0.901 | 0.674 / 0.918 / 0.724 | 48.7% / 66.1% | 9.8% / 47.8% | 0.0% / 0.9% |
| Varying_Length/cross_length_140 | 446 / 448 | 0.883 | 0.718 / 0.908 / 0.687 | 49.6% / 64.8% | 8.7% / 48.4% | 0.0% / 0.7% |
| Varying_Length/cross_length_160 | 448 / 450 | 0.869 | 0.693 / 0.903 / 0.642 | 51.8% / 65.2% | 4.0% / 50.4% | 0.0% / 0.2% |
| Varying_Length/cross_length_180 | 449 / 450 | 0.871 | 0.696 / 0.896 / 0.621 | 49.9% / 65.5% | 4.0% / 49.7% | 0.0% / 0.2% |
| Varying_Length/cross_length_20 | 440 / 443 | 0.969 | 0.502 / 0.964 / 0.923 | 45.0% / 80.2% | 20.7% / 43.9% | 4.5% / 10.4% |
| Varying_Length/cross_length_200 | 446 / 449 | 0.866 | 0.712 / 0.903 / 0.598 | 54.3% / 66.8% | 4.7% / 53.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 444 / 448 | 0.843 | 0.682 / 0.890 / 0.583 | 55.0% / 65.1% | 2.7% / 53.2% | 0.0% / 0.2% |
| Varying_Length/cross_length_240 | 449 / 449 | 0.863 | 0.700 / 0.893 / 0.562 | 54.8% / 67.0% | 3.8% / 53.2% | 0.0% / 0.4% |
| Varying_Length/cross_length_260 | 448 / 448 | 0.835 | 0.685 / 0.877 / 0.550 | 53.1% / 64.7% | 3.1% / 51.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 445 / 450 | 0.854 | 0.685 / 0.893 / 0.511 | 53.3% / 67.9% | 1.6% / 52.4% | 0.0% / 0.0% |
| Varying_Length/cross_length_300 | 449 / 447 | 0.812 | 0.685 / 0.877 / 0.467 | 48.1% / 61.9% | 1.1% / 46.3% | 0.0% / 0.4% |
| Varying_Length/cross_length_320 | 450 / 444 | 0.802 | 0.710 / 0.871 / 0.461 | 47.6% / 59.6% | 2.0% / 46.2% | 0.0% / 0.0% |
| Varying_Length/cross_length_340 | 450 / 444 | 0.815 | 0.707 / 0.884 / 0.436 | 45.8% / 60.4% | 4.4% / 43.8% | 0.0% / 0.2% |
| Varying_Length/cross_length_360 | 450 / 448 | 0.806 | 0.710 / 0.888 / 0.445 | 45.8% / 62.0% | 5.6% / 44.4% | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 447 / 447 | 0.975 | 0.535 / 0.979 / 0.890 | 62.0% / 86.8% | 21.9% / 60.2% | 3.6% / 17.2% |
| Varying_Length/cross_length_60 | 450 / 449 | 0.953 | 0.628 / 0.971 / 0.822 | 56.7% / 79.1% | 17.1% / 55.1% | 1.1% / 5.3% |
| Varying_Length/cross_length_80 | 450 / 449 | 0.926 | 0.640 / 0.947 / 0.786 | 51.1% / 70.7% | 13.1% / 50.0% | 0.7% / 2.4% |

### all (42328 AI, 34209 clean human, 8061 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.914 | 0.853 | 67.8% | 79.2% | – |
| p_lm_features_gpt2 | 0.724 | 0.686 | 19.2% | 33.3% | – |
| p_modernbert | 0.934 | 0.867 | 69.9% | 81.0% | – |
| p_classical_tfidf | 0.705 | 0.699 | 15.6% | 24.4% | – |

Fused at **our** thresholds: 1 % → TPR 22.7%, human FPR 0.2% (attacked humans 2.6%); 5 % → TPR 67.0%, human FPR 0.9% (attacked 8.6%), F1 0.791.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 6936 exact, 7619 exact-or-near of 59981 texts; by split {'test': 3613, 'adversarial': 1590, 'unseen_gen': 1536, 'unseen_domain': 639, 'calib_ood': 162, 'train': 68, 'calib': 11}; 241 excluded from `independent`.


### independent (30457 AI, 29273 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.914 | 0.863 | 14.4% | 73.3% | – |
| p_lm_features_gpt2 | 0.633 | 0.676 | 1.6% | 9.1% | – |
| p_modernbert | 0.944 | 0.871 | 61.2% | 77.7% | – |
| p_classical_tfidf | 0.591 | 0.682 | 2.7% | 7.5% | – |

Fused at **our** thresholds: 1 % → TPR 23.0%, human FPR 1.8% (attacked humans –); 5 % → TPR 76.6%, human FPR 6.0% (attacked –), F1 0.840.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 919 / 0 | 0.914 | 0.673 / 0.952 / 0.424 | 8.4% / 65.5% | 12.5% / 72.1% | – / – |
| 30B | 936 / 0 | 0.892 | 0.681 / 0.935 / 0.439 | 9.0% / 59.4% | 13.2% / 66.0% | – / – |
| 65B | 929 / 0 | 0.888 | 0.674 / 0.931 / 0.428 | 9.0% / 57.8% | 13.7% / 63.8% | – / – |
| 7B | 922 / 0 | 0.926 | 0.658 / 0.961 / 0.426 | 8.0% / 69.5% | 14.0% / 76.0% | – / – |
| GLM130B | 918 / 0 | 0.941 | 0.695 / 0.972 / 0.509 | 8.0% / 81.7% | 16.0% / 84.5% | – / – |
| bloom_7b | 866 / 0 | 0.961 | 0.534 / 0.989 / 0.607 | 16.1% / 94.5% | 25.3% / 95.4% | – / – |
| flan_t5_base | 943 / 0 | 0.877 | 0.576 / 0.901 / 0.700 | 12.2% / 49.8% | 19.9% / 53.8% | – / – |
| flan_t5_large | 940 / 0 | 0.866 | 0.567 / 0.894 / 0.688 | 11.3% / 50.1% | 19.4% / 54.3% | – / – |
| flan_t5_small | 932 / 0 | 0.865 | 0.538 / 0.890 / 0.706 | 12.3% / 45.1% | 19.0% / 49.0% | – / – |
| flan_t5_xl | 911 / 0 | 0.885 | 0.416 / 0.913 / 0.686 | 9.8% / 56.4% | 19.1% / 61.6% | – / – |
| flan_t5_xxl | 932 / 0 | 0.930 | 0.691 / 0.948 / 0.715 | 22.1% / 76.1% | 34.7% / 78.5% | – / – |
| gpt-3.5-trubo | 2262 / 0 | 0.967 | 0.794 / 0.989 / 0.611 | 21.5% / 93.1% | 34.3% / 94.6% | – / – |
| gpt4 | 800 / 0 | 0.941 | 0.724 / 0.969 / 0.590 | 13.9% / 84.6% | 24.5% / 87.4% | – / – |
| gpt4_para | 799 / 0 | 0.783 | 0.592 / 0.835 / 0.531 | 3.3% / 39.5% | 8.6% / 44.3% | – / – |
| gpt_j | 762 / 0 | 0.966 | 0.505 / 0.994 / 0.593 | 15.2% / 95.9% | 24.4% / 97.0% | – / – |
| gpt_neox | 680 / 0 | 0.969 | 0.185 / 0.994 / 0.685 | 17.4% / 94.4% | 30.1% / 96.3% | – / – |
| human | 0 / 29273 | – | – / – / – | – / – | – / – | 1.8% / 6.0% |
| human_para | 800 / 0 | 0.500 | 0.534 / 0.569 / 0.412 | 0.4% / 9.1% | 0.9% / 10.4% | – / – |
| opt_1.3b | 906 / 0 | 0.939 | 0.639 / 0.970 / 0.558 | 14.7% / 82.8% | 22.5% / 85.9% | – / – |
| opt_125m | 885 / 0 | 0.905 | 0.691 / 0.944 / 0.516 | 9.5% / 65.8% | 17.3% / 70.8% | – / – |
| opt_13b | 807 / 0 | 0.964 | 0.276 / 0.986 / 0.729 | 25.4% / 91.0% | 39.9% / 91.9% | – / – |
| opt_2.7b | 901 / 0 | 0.954 | 0.553 / 0.982 / 0.611 | 16.4% / 89.2% | 25.9% / 91.3% | – / – |
| opt_30b | 906 / 0 | 0.959 | 0.415 / 0.985 / 0.661 | 20.2% / 91.8% | 29.4% / 92.7% | – / – |
| opt_350m | 885 / 0 | 0.951 | 0.623 / 0.975 / 0.675 | 23.7% / 85.2% | 33.1% / 87.6% | – / – |
| opt_6.7b | 886 / 0 | 0.939 | 0.609 / 0.969 / 0.580 | 16.3% / 80.2% | 24.4% / 83.5% | – / – |
| opt_iml_30b | 903 / 0 | 0.947 | 0.543 / 0.976 / 0.599 | 15.1% / 85.9% | 24.1% / 88.3% | – / – |
| opt_iml_max_1.3b | 925 / 0 | 0.924 | 0.659 / 0.956 / 0.582 | 13.5% / 72.4% | 21.5% / 78.2% | – / – |
| t0_11b | 882 / 0 | 0.918 | 0.549 / 0.937 / 0.722 | 16.6% / 67.3% | 25.4% / 70.3% | – / – |
| t0_3b | 942 / 0 | 0.910 | 0.604 / 0.931 / 0.698 | 15.0% / 62.7% | 24.5% / 67.1% | – / – |
| text-davinci-002 | 2170 / 0 | 0.919 | 0.860 / 0.949 / 0.556 | 14.2% / 72.6% | 22.7% / 76.5% | – / – |
| text-davinci-003 | 2208 / 0 | 0.953 | 0.866 / 0.977 / 0.562 | 18.6% / 86.6% | 28.3% / 89.2% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| cmv | 2513 / 2354 | 0.992 | 0.727 / 0.995 / 0.831 | 7.7% / 81.4% | 18.3% / 84.8% | 0.1% / 0.4% |
| cnn | 600 / 200 | 0.760 | 0.431 / 0.776 / 0.695 | 0.5% / 21.8% | 1.2% / 25.2% | 0.0% / 0.5% |
| dialogsum | 600 / 162 | 0.698 | 0.417 / 0.714 / 0.625 | 7.5% / 61.2% | 17.2% / 65.0% | 5.6% / 33.3% |
| eli5 | 3193 / 3154 | 0.960 | 0.725 / 0.974 / 0.691 | 14.9% / 74.9% | 28.0% / 77.6% | 0.8% / 2.9% |
| hswag | 3053 / 3272 | 0.882 | 0.630 / 0.942 / 0.350 | 29.8% / 88.9% | 47.8% / 90.8% | 7.7% / 22.2% |
| imdb | 599 / 200 | 0.878 | 0.639 / 0.904 / 0.755 | 0.7% / 48.4% | 2.5% / 51.1% | 0.0% / 0.5% |
| pubmed | 600 / 200 | 0.759 | 0.720 / 0.771 / 0.653 | 14.7% / 46.3% | 24.5% / 48.2% | 2.0% / 8.5% |
| roct | 3186 / 3275 | 0.937 | 0.446 / 0.945 / 0.377 | 1.4% / 74.9% | 3.9% / 78.1% | 0.1% / 2.6% |
| sci_gen | 2239 / 2524 | 0.984 | 0.682 / 0.992 / 0.759 | 67.2% / 96.6% | 79.8% / 97.4% | 2.7% / 7.3% |
| squad | 2496 / 2429 | 0.930 | 0.569 / 0.954 / 0.588 | 9.1% / 68.0% | 17.7% / 73.0% | 0.9% / 5.0% |
| tldr | 2441 / 2534 | 0.923 | 0.606 / 0.967 / 0.584 | 29.9% / 91.9% | 46.7% / 93.4% | 5.6% / 16.5% |
| wp | 3136 / 3099 | 0.994 | 0.757 / 0.996 / 0.820 | 2.2% / 70.0% | 5.8% / 74.6% | 0.0% / 0.4% |
| xsum | 3254 / 3218 | 0.979 | 0.609 / 0.982 / 0.754 | 2.5% / 66.9% | 6.3% / 72.9% | 0.1% / 0.9% |
| yelp | 2547 / 2652 | 0.920 | 0.629 / 0.952 / 0.556 | 0.8% / 48.5% | 2.2% / 52.7% | 0.0% / 0.3% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 28858 / 29273 | 0.929 | 0.637 / 0.957 / 0.598 | 15.1% / 76.0% | 24.1% / 79.4% | 1.8% / 6.0% |
| paraphrase_gpt35 | 1599 / 0 | 0.641 | 0.563 / 0.702 / 0.472 | 1.8% / 24.3% | 4.8% / 27.3% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 13033 / 12947 | 0.836 | 0.561 / 0.875 / 0.511 | 14.6% / 64.5% | 24.5% / 68.3% | 3.6% / 11.3% |
| 101-200 | 6540 / 7167 | 0.943 | 0.749 / 0.966 / 0.578 | 16.5% / 81.4% | 26.1% / 83.9% | 0.9% / 3.6% |
| 201-300 | 3662 / 3282 | 0.970 | 0.784 / 0.985 / 0.674 | 14.2% / 81.8% | 21.6% / 84.5% | 0.2% / 0.7% |
| 301-400 | 2003 / 1815 | 0.975 | 0.710 / 0.983 / 0.758 | 12.5% / 77.4% | 17.4% / 80.7% | 0.1% / 0.3% |
| >400 | 5219 / 4062 | 0.985 | 0.749 / 0.989 / 0.809 | 12.5% / 77.4% | 18.9% / 81.2% | 0.0% / 0.1% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 762 | – | – / – / – | – / – | – / – | 1.7% / 9.6% |
| ood_gpt4: | 800 / 0 | 0.941 | 0.724 / 0.969 / 0.590 | 13.9% / 84.6% | 24.5% / 87.4% | – / – |
| ood_gpt4_para: | 1599 / 0 | 0.641 | 0.563 / 0.702 / 0.472 | 1.8% / 24.3% | 4.8% / 27.3% | – / – |
| test | 0 / 28511 | – | – / – / – | – / – | – / – | 1.8% / 5.9% |
| test:continuation | 24207 / 0 | 0.923 | 0.599 / 0.952 / 0.604 | 14.9% / 73.2% | 23.4% / 76.8% | – / – |
| test:specified | 1891 / 0 | 0.964 | 0.860 / 0.986 / 0.577 | 16.5% / 90.3% | 27.8% / 92.4% | – / – |
| test:topical | 1960 / 0 | 0.964 | 0.861 / 0.990 / 0.538 | 17.7% / 93.5% | 29.0% / 95.4% | – / – |

### all (30469 AI, 29502 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.914 | 0.862 | 14.5% | 73.4% | – |
| p_lm_features_gpt2 | 0.633 | 0.674 | 1.7% | 9.1% | – |
| p_modernbert | 0.944 | 0.871 | 61.3% | 77.7% | – |
| p_classical_tfidf | 0.592 | 0.681 | 2.7% | 7.5% | – |

Fused at **our** thresholds: 1 % → TPR 23.1%, human FPR 1.8% (attacked humans –); 5 % → TPR 76.6%, human FPR 6.0% (attacked –), F1 0.840.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 8804 exact, 10751 exact-or-near of 99999 texts; by split {'test': 6560, 'adversarial': 3033, 'unseen_gen': 909, 'train': 151, 'calib': 85, 'calib_ood': 8, 'unseen_domain': 5}; 244 excluded from `independent`.


### independent (83256 AI, 5845 clean human, 10336 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.964 | 0.954 | 81.8% | 92.0% | 78.7% / 92.7% |
| p_lm_features_gpt2 | 0.753 | 0.911 | 30.9% | 45.0% | 34.4% / 49.9% |
| p_modernbert | 0.979 | 0.965 | 83.7% | 92.6% | 83.1% / 92.6% |
| p_classical_tfidf | 0.750 | 0.911 | 23.5% | 37.3% | 33.1% / 49.9% |

Fused at **our** thresholds: 1 % → TPR 34.7%, human FPR 0.3% (attacked humans 0.9%); 5 % → TPR 86.5%, human FPR 1.5% (attacked 3.1%), F1 0.925.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| chatgpt | 3501 / 0 | 0.995 | 0.894 / 0.999 / 0.862 | 96.3% / 99.5% | 44.2% / 98.5% | – / – |
| cohere | 3573 / 0 | 0.908 | 0.766 / 0.933 / 0.668 | 37.1% / 64.8% | 20.5% / 46.5% | – / – |
| cohere-chat | 3555 / 0 | 0.961 | 0.897 / 0.970 / 0.767 | 69.1% / 84.6% | 33.7% / 75.2% | – / – |
| gpt2 | 10620 / 0 | 0.971 | 0.846 / 0.982 / 0.776 | 79.9% / 90.5% | 37.1% / 84.9% | – / – |
| gpt3 | 3554 / 0 | 0.984 | 0.958 / 0.988 / 0.774 | 78.2% / 94.0% | 35.3% / 86.1% | – / – |
| gpt4 | 3598 / 0 | 0.978 | 0.785 / 0.982 / 0.816 | 77.3% / 91.7% | 33.6% / 83.0% | – / – |
| human | 0 / 16181 | – | – / – / – | – / – | – / – | 0.7% / 2.5% |
| llama-chat | 11212 / 0 | 0.986 | 0.780 / 0.992 / 0.792 | 83.6% / 95.2% | 26.1% / 89.2% | – / – |
| mistral | 10556 / 0 | 0.961 | 0.692 / 0.973 / 0.794 | 78.3% / 88.4% | 32.6% / 83.4% | – / – |
| mistral-chat | 10598 / 0 | 0.992 | 0.859 / 0.996 / 0.817 | 91.4% / 98.3% | 31.0% / 95.2% | – / – |
| mpt | 11304 / 0 | 0.967 | 0.514 / 0.979 / 0.861 | 84.7% / 90.9% | 47.4% / 87.2% | – / – |
| mpt-chat | 11185 / 0 | 0.991 | 0.703 / 0.995 / 0.858 | 89.9% / 97.1% | 36.0% / 93.5% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 20694 / 3628 | 0.983 | 0.803 / 0.985 / 0.917 | 94.0% / 98.2% | 88.5% / 95.0% | 2.8% / 8.4% |
| books | 20930 / 4901 | 0.979 | 0.826 / 0.986 / 0.808 | 80.3% / 90.0% | 11.1% / 85.2% | 0.0% / 0.4% |
| news | 20920 / 4902 | 0.960 | 0.715 / 0.968 / 0.762 | 71.1% / 85.3% | 13.6% / 77.5% | 0.0% / 0.7% |
| poetry | 20712 / 2750 | 0.985 | 0.734 / 0.990 / 0.854 | 82.2% / 94.7% | 26.3% / 88.7% | 0.4% / 1.9% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 5507 / 854 | 0.977 | 0.809 / 0.986 / 0.796 | 84.4% / 92.7% | 37.9% / 87.9% | 0.6% / 2.1% |
| article_deletion | 5387 / 837 | 0.956 | 0.799 / 0.963 / 0.825 | 79.1% / 86.8% | 36.1% / 82.2% | 0.2% / 0.7% |
| homoglyph | 5312 / 852 | 0.979 | 0.820 / 0.988 / 0.801 | 85.4% / 93.3% | 40.0% / 88.8% | 1.1% / 3.2% |
| insert_paragraphs | 4773 / 852 | 0.981 | 0.819 / 0.988 / 0.813 | 86.0% / 93.6% | 41.3% / 89.1% | 0.9% / 2.8% |
| none | 20385 / 5845 | 0.983 | 0.669 / 0.990 / 0.827 | 83.9% / 94.7% | 29.4% / 89.4% | 0.3% / 1.5% |
| number | 4562 / 871 | 0.982 | 0.817 / 0.989 / 0.818 | 86.7% / 94.0% | 42.4% / 90.0% | 0.8% / 3.1% |
| paraphrase | 4648 / 877 | 0.961 | 0.880 / 0.974 / 0.712 | 63.5% / 84.6% | 30.5% / 73.2% | 4.6% / 15.1% |
| perplexity_misspelling | 4828 / 832 | 0.977 | 0.805 / 0.985 / 0.813 | 84.5% / 92.5% | 39.9% / 87.9% | 0.6% / 1.8% |
| synonym | 4704 / 856 | 0.952 | 0.732 / 0.963 / 0.797 | 73.1% / 86.3% | 37.3% / 79.0% | 0.0% / 0.2% |
| upper_lower | 4707 / 842 | 0.965 | 0.742 / 0.975 / 0.814 | 79.1% / 89.4% | 40.2% / 83.6% | 0.5% / 1.1% |
| whitespace | 10890 / 1818 | 0.983 | 0.693 / 0.990 / 0.832 | 83.8% / 94.1% | 32.7% / 88.8% | 0.6% / 2.1% |
| zero_width_space | 7553 / 845 | 0.974 | 0.828 / 0.985 / 0.776 | 82.3% / 91.6% | 30.7% / 86.3% | 0.6% / 2.7% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 8902 / 65 | 0.991 | 0.675 / 0.992 / 0.934 | 86.6% / 96.2% | 57.1% / 90.3% | 0.0% / 1.5% |
| 101-200 | 29606 / 4817 | 0.963 | 0.745 / 0.977 / 0.712 | 83.4% / 94.2% | 37.9% / 88.3% | 1.8% / 6.3% |
| 201-300 | 18270 / 5995 | 0.981 | 0.811 / 0.987 / 0.782 | 81.8% / 92.2% | 28.6% / 86.8% | 0.4% / 1.4% |
| 301-400 | 21887 / 1771 | 0.967 | 0.720 / 0.978 / 0.811 | 79.0% / 88.1% | 27.7% / 83.3% | 0.1% / 0.8% |
| >400 | 4591 / 3533 | 0.981 | 0.725 / 0.988 / 0.831 | 76.6% / 88.5% | 29.6% / 82.7% | 0.1% / 0.3% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 16181 | – | – / – / – | – / – | – / – | 0.7% / 2.5% |
| greedy | 30713 / 0 | 0.985 | 0.932 / 0.991 / 0.817 | 86.4% / 95.0% | 36.7% / 90.3% | – / – |
| greedy+rep | 10863 / 0 | 0.994 | 0.802 / 0.997 / 0.842 | 94.3% / 98.5% | 46.3% / 96.6% | – / – |
| sampling | 19787 / 0 | 0.938 | 0.826 / 0.955 / 0.735 | 62.9% / 79.3% | 29.0% / 69.1% | – / – |
| sampling+rep | 21893 / 0 | 0.986 | 0.430 / 0.993 / 0.846 | 86.4% / 96.1% | 31.4% / 92.0% | – / – |

### all (83462 AI, 5850 clean human, 10354 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.964 | 0.954 | 81.9% | 92.0% | 78.7% / 92.7% |
| p_lm_features_gpt2 | 0.753 | 0.912 | 30.9% | 45.1% | 34.4% / 50.0% |
| p_modernbert | 0.979 | 0.965 | 83.8% | 92.6% | 83.1% / 92.6% |
| p_classical_tfidf | 0.751 | 0.912 | 23.6% | 37.4% | 33.2% / 50.0% |

Fused at **our** thresholds: 1 % → TPR 34.9%, human FPR 0.3% (attacked humans 0.9%); 5 % → TPR 86.6%, human FPR 1.5% (attacked 3.1%), F1 0.926.

