# Benchmark results: calibration 2026.12.2

Run `timing-L4-2026.12.2-20261207-1947` (timing), 2026-12-07T22:49:02+00:00. Scores are the mean over a text's windows. `bench` thresholds are oracle thresholds chosen on each benchmark's own clean human texts; `ours` are the published operating points (1 % = likely AI, 5 % = uncertain).


## detectrl

**Independence:** modernbert: independent of DetectRL (base trained on MAGE; fine-tune on our train split); maps_fusion_thresholds: DetectRL itself was never used. DetectRL-X (same authors, newer generators) is in our evaluation splits, and half of its unseen-domain human texts chose the 2026.12.2 thresholds (calib_ood). Its human genres (XSum, WritingPrompts, Yelp) also occur in MAGE, so the duplicate check matters here

**Overlap with our windows:** 0 exact, 4 exact-or-near of 2000 texts; by split {'train': 3, 'adversarial': 1}; 3 excluded from `independent`.


### independent (1006 AI, 819 clean human, 171 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.917 | 0.856 | 63.9% | 79.7% | – |
| p_lm_features_gpt2 | 0.732 | 0.696 | 11.4% | 32.5% | – |
| p_modernbert | 0.937 | 0.878 | 67.0% | 82.2% | – |
| p_classical_tfidf | 0.709 | 0.705 | 14.3% | 25.6% | – |

Fused at **our** thresholds: 1 % → TPR 21.8%, human FPR 0.4% (attacked humans 3.5%); 5 % → TPR 67.8%, human FPR 1.7% (attacked 11.1%), F1 0.793.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 188 / 0 | 0.891 | 0.693 / 0.923 / 0.670 | 46.3% / 70.7% | 7.4% / 50.0% | – / – |
| ChatGPT | 200 / 0 | 0.957 | 0.689 / 0.959 / 0.769 | 78.0% / 89.5% | 30.0% / 82.0% | – / – |
| Claude-instant | 213 / 0 | 0.867 | 0.541 / 0.901 / 0.724 | 41.8% / 63.8% | 17.8% / 46.0% | – / – |
| Google-PaLM | 196 / 0 | 0.943 | 0.798 / 0.963 / 0.728 | 74.0% / 84.7% | 25.5% / 77.6% | – / – |
| Llama-2-70b | 209 / 0 | 0.967 | 0.851 / 0.983 / 0.680 | 79.4% / 90.0% | 27.3% / 83.3% | – / – |
| human | 0 / 990 | – | – / – / – | – / – | – / – | 0.9% / 3.3% |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 907 / 171 | 0.925 | 0.723 / 0.946 / 0.712 | 64.5% / 80.0% | 22.1% / 68.2% | 3.5% / 11.1% |
| arxiv | 24 / 181 | 0.942 | 0.806 / 0.917 / 0.904 | 75.0% / 87.5% | 66.7% / 75.0% | 0.6% / 5.5% |
| writing_prompt | 21 / 265 | 0.891 | 0.543 / 0.909 / 0.673 | 57.1% / 76.2% | 0.0% / 61.9% | 0.8% / 1.5% |
| xsum | 30 / 170 | 0.961 | 0.506 / 0.982 / 0.875 | 53.3% / 73.3% | 6.7% / 56.7% | 0.0% / 0.0% |
| yelp_review | 24 / 203 | 0.976 | 0.692 / 0.986 / 0.800 | 50.0% / 70.8% | 4.2% / 62.5% | 0.0% / 0.0% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| adversarial_character_human | 0 / 36 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_llm | 70 / 0 | 0.906 | 0.279 / 0.942 / 0.728 | 40.0% / 71.4% | 11.4% / 50.0% | – / – |
| adversarial_character_word_human | 0 / 21 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_character_word_llm | 73 / 0 | 0.914 | 0.565 / 0.951 / 0.697 | 50.7% / 76.7% | 16.4% / 53.4% | – / – |
| adversarial_word_human | 0 / 29 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |
| adversarial_word_llm | 78 / 0 | 0.846 | 0.551 / 0.878 / 0.741 | 34.6% / 61.5% | 14.1% / 39.7% | – / – |
| none | 392 / 819 | 0.964 | 0.826 / 0.980 / 0.732 | 80.1% / 88.3% | 29.6% / 83.4% | 0.4% / 1.7% |
| paraphrase_back_translation_human | 0 / 36 | – | – / – / – | – / – | – / – | 0.0% / 2.8% |
| paraphrase_back_translation_llm | 74 / 0 | 0.645 | 0.504 / 0.685 / 0.621 | 8.1% / 21.6% | 5.4% / 8.1% | – / – |
| paraphrase_dipper_human | 0 / 16 | – | – / – / – | – / – | – / – | 0.0% / 25.0% |
| paraphrase_dipper_llm | 70 / 7 | 0.977 | 0.899 / 0.988 / 0.672 | 81.4% / 94.3% | 21.4% / 85.7% | 42.9% / 100.0% |
| paraphrase_polish_human | 0 / 26 | – | – / – / – | – / – | – / – | 11.5% / 26.9% |
| paraphrase_polish_llm | 90 / 0 | 0.975 | 0.705 / 0.982 / 0.805 | 74.4% / 90.0% | 25.6% / 77.8% | – / – |
| prompt_SICO | 87 / 0 | 0.949 | 0.768 / 0.969 / 0.721 | 69.0% / 86.2% | 20.7% / 71.3% | – / – |
| prompt_few_shot | 72 / 0 | 0.972 | 0.831 / 0.985 / 0.610 | 65.3% / 88.9% | 16.7% / 72.2% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 144 / 61 | 0.884 | 0.690 / 0.905 / 0.632 | 68.8% / 88.2% | 33.3% / 71.5% | 4.9% / 13.1% |
| 101-200 | 400 / 392 | 0.920 | 0.774 / 0.944 / 0.688 | 65.8% / 81.2% | 30.8% / 69.0% | 1.0% / 4.3% |
| 201-300 | 305 / 383 | 0.933 | 0.667 / 0.946 / 0.736 | 61.6% / 76.4% | 15.4% / 64.9% | 0.5% / 2.1% |
| 301-400 | 157 / 151 | 0.936 | 0.637 / 0.959 / 0.795 | 59.2% / 74.5% | 0.6% / 66.9% | 0.0% / 0.0% |
| >400 | 0 / 3 | – | – / – / – | – / – | – / – | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| Data_Mixing/data_mixing_attacks | 22 / 30 | 0.984 | 0.671 / 0.985 / 0.917 | 77.3% / 90.9% | 54.5% / 77.3% | 0.0% / 10.0% |
| Data_Mixing/llm_centered_mixing | 22 / 30 | 0.789 | 0.723 / 0.882 / 0.524 | 27.3% / 36.4% | 13.6% / 31.8% | 0.0% / 3.3% |
| Data_Mixing/multi_llm_mixing | 24 / 17 | 0.982 | 0.850 / 0.994 / 0.621 | 87.5% / 91.7% | 12.5% / 87.5% | 0.0% / 0.0% |
| Data_Mixing_Human/data_mixing_attacks | 29 / 19 | 0.994 | 0.888 / 0.998 / 0.906 | 93.1% / 96.6% | 62.1% / 96.6% | 0.0% / 0.0% |
| Data_Mixing_Human/human_centered_mixing | 30 / 14 | 0.965 | 0.832 / 0.985 / 0.680 | 83.3% / 90.0% | 23.3% / 86.7% | 0.0% / 7.1% |
| Data_Mixing_Human/multi_human_mixing | 20 / 27 | 0.976 | 0.838 / 0.993 / 0.698 | 80.0% / 90.0% | 20.0% / 85.0% | 0.0% / 0.0% |
| Direct_Prompt/direct_prompt | 24 / 26 | 0.964 | 0.801 / 0.984 / 0.784 | 79.2% / 83.3% | 33.3% / 79.2% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_arxiv | 24 / 20 | 0.979 | 0.572 / 0.962 / 0.970 | 75.0% / 87.5% | 66.7% / 75.0% | 0.0% / 5.0% |
| Multi_Domain/multi_domains_writing_prompt | 21 / 17 | 0.868 | 0.559 / 0.885 / 0.604 | 57.1% / 76.2% | 0.0% / 61.9% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_xsum | 30 / 23 | 0.930 | 0.658 / 0.963 / 0.719 | 53.3% / 73.3% | 6.7% / 56.7% | 0.0% / 0.0% |
| Multi_Domain/multi_domains_yelp_review | 24 / 18 | 0.923 | 0.700 / 0.957 / 0.647 | 50.0% / 70.8% | 4.2% / 62.5% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_ChatGPT | 20 / 25 | 0.807 | 0.596 / 0.797 / 0.619 | 60.0% / 70.0% | 20.0% / 65.0% | 0.0% / 0.0% |
| Multi_LLM/multi_llms_Claude-instant | 24 / 36 | 0.760 | 0.449 / 0.815 / 0.706 | 29.2% / 50.0% | 12.5% / 33.3% | 0.0% / 5.6% |
| Multi_LLM/multi_llms_Google-PaLM | 22 / 26 | 0.911 | 0.730 / 0.949 / 0.715 | 50.0% / 72.7% | 13.6% / 54.5% | 3.8% / 3.8% |
| Multi_LLM/multi_llms_Llama-2-70b | 29 / 27 | 0.965 | 0.836 / 0.985 / 0.644 | 82.8% / 93.1% | 27.6% / 86.2% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_attacks_llm | 26 / 29 | 0.899 | 0.752 / 0.927 / 0.710 | 69.2% / 73.1% | 26.9% / 69.2% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_back_translation_llm | 28 / 21 | 0.671 | 0.426 / 0.677 / 0.698 | 10.7% / 25.0% | 7.1% / 10.7% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_dipper_llm | 33 / 27 | 0.981 | 0.869 / 0.991 / 0.674 | 75.8% / 93.9% | 27.3% / 78.8% | 0.0% / 0.0% |
| Paraphrase_Attacks/paraphrase_polish_llm | 31 / 17 | 0.985 | 0.735 / 0.988 / 0.832 | 83.9% / 93.5% | 41.9% / 87.1% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_attacks_human | 22 / 24 | 0.971 | 0.784 / 0.986 / 0.681 | 81.8% / 86.4% | 4.5% / 81.8% | 16.7% / 37.5% |
| Paraphrase_Attacks_Human/paraphrase_back_translation_human | 24 / 29 | 0.992 | 0.864 / 0.998 / 0.725 | 87.5% / 100.0% | 16.7% / 91.7% | 0.0% / 0.0% |
| Paraphrase_Attacks_Human/paraphrase_dipper_human | 18 / 16 | 0.962 | 0.789 / 0.986 / 0.725 | 72.2% / 83.3% | 38.9% / 83.3% | 0.0% / 25.0% |
| Paraphrase_Attacks_Human/paraphrase_polish_human | 26 / 16 | 0.979 | 0.771 / 0.983 / 0.786 | 80.8% / 88.5% | 38.5% / 80.8% | 12.5% / 37.5% |
| Perturbation_Attacks/perturbation_attacks_llm | 23 / 33 | 0.934 | 0.499 / 0.961 / 0.692 | 52.2% / 82.6% | 17.4% / 73.9% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_character_llm | 21 / 21 | 0.951 | 0.224 / 0.967 / 0.782 | 47.6% / 76.2% | 14.3% / 47.6% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_sent_llm | 22 / 31 | 0.899 | 0.593 / 0.955 / 0.745 | 59.1% / 72.7% | 22.7% / 63.6% | 0.0% / 0.0% |
| Perturbation_Attacks/perturbation_word_llm | 23 / 23 | 0.872 | 0.572 / 0.899 / 0.707 | 30.4% / 69.6% | 13.0% / 43.5% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_attacks_human | 27 / 15 | 0.960 | 0.835 / 0.985 / 0.724 | 81.5% / 92.6% | 37.0% / 85.2% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_character_human | 28 / 30 | 0.979 | 0.855 / 0.990 / 0.762 | 89.3% / 96.4% | 39.3% / 89.3% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_sent_human | 18 / 17 | 0.994 | 0.822 / 0.998 / 0.788 | 83.3% / 100.0% | 44.4% / 88.9% | 0.0% / 0.0% |
| Perturbation_Attacks_Human/perturbation_word_human | 22 / 24 | 0.975 | 0.870 / 0.977 / 0.789 | 95.5% / 95.5% | 27.3% / 95.5% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_ICO_llm | 25 / 29 | 0.954 | 0.720 / 0.968 / 0.727 | 80.0% / 92.0% | 20.0% / 84.0% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_attacks_llm | 19 / 29 | 0.965 | 0.767 / 0.976 / 0.657 | 73.7% / 89.5% | 15.8% / 73.7% | 0.0% / 0.0% |
| Prompt_Attacks/prompt_few_shot_llm | 17 / 25 | 0.983 | 0.830 / 0.985 / 0.599 | 52.9% / 94.1% | 11.8% / 64.7% | 0.0% / 0.0% |
| Varying_Length/cross_length_100 | 14 / 15 | 0.978 | 0.856 / 0.971 / 0.807 | 78.6% / 85.7% | 21.4% / 78.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_120 | 14 / 10 | 0.909 | 0.632 / 0.958 / 0.754 | 50.0% / 78.6% | 7.1% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_140 | 14 / 9 | 0.849 | 0.772 / 0.877 / 0.681 | 50.0% / 71.4% | 0.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_160 | 9 / 11 | 0.911 | 0.602 / 0.852 / 0.709 | 33.3% / 44.4% | 0.0% / 33.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_180 | 15 / 10 | 0.934 | 0.659 / 0.975 / 0.653 | 40.0% / 66.7% | 6.7% / 40.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_20 | 12 / 12 | 0.979 | 0.755 / 0.971 / 0.948 | 58.3% / 91.7% | 33.3% / 58.3% | 16.7% / 25.0% |
| Varying_Length/cross_length_200 | 10 / 8 | 0.794 | 0.828 / 0.859 / 0.474 | 40.0% / 50.0% | 0.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_220 | 10 / 9 | 0.864 | 0.736 / 0.881 / 0.621 | 40.0% / 60.0% | 10.0% / 50.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_240 | 6 / 13 | 0.991 | 0.708 / 0.997 / 0.694 | 83.3% / 100.0% | 0.0% / 83.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_260 | 9 / 11 | 0.686 | 0.526 / 0.790 / 0.520 | 33.3% / 33.3% | 0.0% / 33.3% | 0.0% / 0.0% |
| Varying_Length/cross_length_280 | 12 / 3 | 0.830 | 0.628 / 0.876 / 0.579 | 25.0% / 66.7% | 8.3% / 25.0% | 0.0% / 0.0% |
| Varying_Length/cross_length_300 | 7 / 10 | 0.861 | 0.819 / 0.886 / 0.499 | 28.6% / 71.4% | 0.0% / 28.6% | 0.0% / 0.0% |
| Varying_Length/cross_length_320 | 9 / 11 | 0.951 | 0.799 / 0.983 / 0.478 | 44.4% / 77.8% | 0.0% / 44.4% | 0.0% / 0.0% |
| Varying_Length/cross_length_340 | 7 / 8 | 0.966 | 0.759 / 0.948 / 0.679 | 57.1% / 85.7% | 0.0% / 85.7% | 0.0% / 0.0% |
| Varying_Length/cross_length_360 | 13 / 14 | 0.736 | 0.663 / 0.868 / 0.383 | 30.8% / 53.8% | 0.0% / 46.2% | 0.0% / 0.0% |
| Varying_Length/cross_length_40 | 9 / 12 | 0.954 | 0.389 / 0.974 / 0.881 | 33.3% / 77.8% | 22.2% / 33.3% | 0.0% / 16.7% |
| Varying_Length/cross_length_60 | 8 / 6 | 0.991 | 0.632 / 0.994 / 0.852 | 75.0% / 100.0% | 0.0% / 87.5% | 0.0% / 0.0% |
| Varying_Length/cross_length_80 | 10 / 7 | 0.913 | 0.679 / 0.952 / 0.794 | 40.0% / 70.0% | 10.0% / 40.0% | 0.0% / 0.0% |

### all (1008 AI, 820 clean human, 171 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.917 | 0.856 | 64.0% | 79.8% | – |
| p_lm_features_gpt2 | 0.733 | 0.697 | 11.6% | 32.6% | – |
| p_modernbert | 0.937 | 0.878 | 67.1% | 82.2% | – |
| p_classical_tfidf | 0.709 | 0.705 | 14.4% | 26.2% | – |

Fused at **our** thresholds: 1 % → TPR 21.9%, human FPR 0.4% (attacked humans 3.5%); 5 % → TPR 67.9%, human FPR 1.7% (attacked 11.1%), F1 0.793.


## mage

**Independence:** modernbert: NOT independent: the base checkpoint GeorgeDrayson/modernbert-ai-detection was trained on MAGE (model card); our fine-tune starts from it; maps_fusion_thresholds: NOT independent: MAGE train is in our training split, MAGE valid in our calibration split; only MAGE test + OOD files are scored here, and exact/near duplicates are flagged

**Overlap with our windows:** 226 exact, 251 exact-or-near of 2000 texts; by split {'test': 110, 'adversarial': 68, 'unseen_gen': 43, 'unseen_domain': 21, 'calib_ood': 6, 'train': 3}; 9 excluded from `independent`.


### independent (1004 AI, 987 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.906 | 0.854 | 12.0% | 74.6% | – |
| p_lm_features_gpt2 | 0.603 | 0.672 | 2.3% | 7.7% | – |
| p_modernbert | 0.935 | 0.866 | 61.9% | 77.6% | – |
| p_classical_tfidf | 0.585 | 0.678 | 1.6% | 7.2% | – |

Fused at **our** thresholds: 1 % → TPR 22.2%, human FPR 1.9% (attacked humans –); 5 % → TPR 74.8%, human FPR 5.4% (attacked –), F1 0.831.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 13B | 26 / 0 | 0.944 | 0.611 / 0.969 / 0.485 | 3.8% / 69.2% | 15.4% / 76.9% | – / – |
| 30B | 31 / 0 | 0.932 | 0.681 / 0.960 / 0.504 | 0.0% / 83.9% | 16.1% / 83.9% | – / – |
| 65B | 29 / 0 | 0.832 | 0.672 / 0.883 / 0.437 | 6.9% / 48.3% | 10.3% / 48.3% | – / – |
| 7B | 32 / 0 | 0.942 | 0.645 / 0.970 / 0.408 | 3.1% / 75.0% | 15.6% / 75.0% | – / – |
| GLM130B | 28 / 0 | 0.968 | 0.683 / 0.992 / 0.409 | 7.1% / 96.4% | 17.9% / 96.4% | – / – |
| bloom_7b | 26 / 0 | 0.976 | 0.509 / 0.999 / 0.629 | 15.4% / 100.0% | 30.8% / 100.0% | – / – |
| flan_t5_base | 37 / 0 | 0.843 | 0.566 / 0.874 / 0.662 | 10.8% / 48.6% | 13.5% / 48.6% | – / – |
| flan_t5_large | 35 / 0 | 0.850 | 0.641 / 0.869 / 0.685 | 11.4% / 45.7% | 14.3% / 45.7% | – / – |
| flan_t5_small | 40 / 0 | 0.822 | 0.574 / 0.848 / 0.678 | 10.0% / 32.5% | 12.5% / 32.5% | – / – |
| flan_t5_xl | 26 / 0 | 0.892 | 0.291 / 0.923 / 0.689 | 15.4% / 53.8% | 19.2% / 53.8% | – / – |
| flan_t5_xxl | 30 / 0 | 0.884 | 0.550 / 0.911 / 0.727 | 20.0% / 66.7% | 30.0% / 66.7% | – / – |
| gpt-3.5-trubo | 69 / 0 | 0.964 | 0.748 / 0.987 / 0.591 | 17.4% / 95.7% | 31.9% / 95.7% | – / – |
| gpt4 | 28 / 0 | 0.970 | 0.660 / 0.992 / 0.606 | 10.7% / 92.9% | 21.4% / 92.9% | – / – |
| gpt4_para | 34 / 0 | 0.735 | 0.511 / 0.815 / 0.472 | 2.9% / 41.2% | 11.8% / 41.2% | – / – |
| gpt_j | 34 / 0 | 0.976 | 0.504 / 0.999 / 0.617 | 17.6% / 100.0% | 29.4% / 100.0% | – / – |
| gpt_neox | 28 / 0 | 0.979 | 0.148 / 0.997 / 0.742 | 17.9% / 96.4% | 39.3% / 96.4% | – / – |
| human | 0 / 987 | – | – / – / – | – / – | – / – | 1.9% / 5.4% |
| human_para | 35 / 0 | 0.425 | 0.432 / 0.509 / 0.352 | 0.0% / 8.6% | 0.0% / 8.6% | – / – |
| opt_1.3b | 24 / 0 | 0.925 | 0.605 / 0.960 / 0.534 | 4.2% / 83.3% | 8.3% / 83.3% | – / – |
| opt_125m | 21 / 0 | 0.898 | 0.680 / 0.924 / 0.452 | 4.8% / 71.4% | 9.5% / 71.4% | – / – |
| opt_13b | 28 / 0 | 0.972 | 0.268 / 0.989 / 0.769 | 25.0% / 92.9% | 46.4% / 92.9% | – / – |
| opt_2.7b | 32 / 0 | 0.969 | 0.481 / 0.987 / 0.655 | 15.6% / 96.9% | 21.9% / 96.9% | – / – |
| opt_30b | 23 / 0 | 0.944 | 0.341 / 0.975 / 0.622 | 13.0% / 91.3% | 17.4% / 91.3% | – / – |
| opt_350m | 21 / 0 | 0.971 | 0.699 / 0.993 / 0.625 | 14.3% / 95.2% | 23.8% / 95.2% | – / – |
| opt_6.7b | 21 / 0 | 0.910 | 0.485 / 0.943 / 0.512 | 9.5% / 71.4% | 23.8% / 71.4% | – / – |
| opt_iml_30b | 30 / 0 | 0.957 | 0.553 / 0.981 / 0.622 | 6.7% / 86.7% | 36.7% / 86.7% | – / – |
| opt_iml_max_1.3b | 35 / 0 | 0.936 | 0.640 / 0.960 / 0.535 | 11.4% / 77.1% | 28.6% / 77.1% | – / – |
| t0_11b | 27 / 0 | 0.920 | 0.541 / 0.929 / 0.784 | 25.9% / 70.4% | 37.0% / 70.4% | – / – |
| t0_3b | 28 / 0 | 0.930 | 0.613 / 0.946 / 0.689 | 7.1% / 64.3% | 21.4% / 64.3% | – / – |
| text-davinci-002 | 63 / 0 | 0.938 | 0.878 / 0.964 / 0.547 | 15.9% / 79.4% | 22.2% / 79.4% | – / – |
| text-davinci-003 | 83 / 0 | 0.967 | 0.857 / 0.985 / 0.569 | 16.9% / 90.4% | 26.5% / 90.4% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| cmv | 65 / 87 | 0.982 | 0.724 / 0.991 / 0.799 | 12.3% / 81.5% | 24.6% / 81.5% | 1.1% / 2.3% |
| cnn | 26 / 3 | 0.452 | 0.526 / 0.618 / 0.231 | 0.0% / 19.2% | 0.0% / 19.2% | 0.0% / 0.0% |
| dialogsum | 19 / 4 | 0.864 | 0.769 / 0.911 / 0.564 | 10.5% / 47.4% | 15.8% / 47.4% | 0.0% / 25.0% |
| eli5 | 96 / 104 | 0.956 | 0.678 / 0.964 / 0.699 | 11.5% / 69.8% | 32.3% / 70.8% | 0.0% / 2.9% |
| hswag | 102 / 121 | 0.881 | 0.612 / 0.924 / 0.376 | 30.4% / 85.3% | 49.0% / 85.3% | 6.6% / 19.8% |
| imdb | 34 / 5 | 0.743 | 0.412 / 0.785 / 0.482 | 0.0% / 58.8% | 2.9% / 58.8% | 0.0% / 0.0% |
| pubmed | 18 / 4 | 0.757 | 0.482 / 0.735 / 0.678 | 11.1% / 50.0% | 33.3% / 50.0% | 25.0% / 25.0% |
| roct | 98 / 118 | 0.971 | 0.393 / 0.973 / 0.393 | 0.0% / 85.7% | 4.1% / 85.7% | 0.0% / 0.0% |
| sci_gen | 72 / 80 | 0.971 | 0.649 / 0.987 / 0.698 | 54.2% / 94.4% | 75.0% / 94.4% | 3.8% / 7.5% |
| squad | 101 / 88 | 0.941 | 0.569 / 0.952 / 0.620 | 6.9% / 75.2% | 18.8% / 75.2% | 2.3% / 3.4% |
| tldr | 73 / 78 | 0.916 | 0.587 / 0.956 / 0.524 | 20.5% / 90.4% | 32.9% / 90.4% | 3.8% / 15.4% |
| wp | 103 / 112 | 1.000 | 0.764 / 0.999 / 0.844 | 1.9% / 77.7% | 5.8% / 77.7% | 0.0% / 0.0% |
| xsum | 109 / 103 | 0.970 | 0.563 / 0.978 / 0.766 | 2.8% / 78.0% | 7.3% / 78.9% | 1.0% / 1.0% |
| yelp | 88 / 80 | 0.929 | 0.632 / 0.957 / 0.561 | 0.0% / 45.5% | 1.1% / 45.5% | 0.0% / 0.0% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| none | 935 / 987 | 0.931 | 0.613 / 0.955 / 0.598 | 12.7% / 78.3% | 23.4% / 78.5% | 1.9% / 5.4% |
| paraphrase_gpt35 | 69 / 0 | 0.578 | 0.471 / 0.660 / 0.411 | 1.4% / 24.6% | 5.8% / 24.6% | – / – |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 422 / 449 | 0.830 | 0.538 / 0.862 / 0.519 | 13.7% / 64.9% | 24.9% / 64.9% | 3.3% / 10.0% |
| 101-200 | 184 / 241 | 0.930 | 0.722 / 0.953 / 0.592 | 16.3% / 81.5% | 28.8% / 81.5% | 1.2% / 2.5% |
| 201-300 | 132 / 108 | 0.941 | 0.747 / 0.965 / 0.698 | 7.6% / 84.8% | 14.4% / 84.8% | 0.9% / 1.9% |
| 301-400 | 76 / 50 | 0.986 | 0.714 / 0.992 / 0.794 | 11.8% / 82.9% | 18.4% / 82.9% | 0.0% / 0.0% |
| >400 | 190 / 139 | 0.983 | 0.733 / 0.992 / 0.805 | 6.8% / 78.9% | 16.8% / 80.0% | 0.0% / 0.0% |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| ood_gpt4 | 0 / 16 | – | – / – / – | – / – | – / – | 6.2% / 12.5% |
| ood_gpt4: | 28 / 0 | 0.970 | 0.660 / 0.992 / 0.606 | 10.7% / 92.9% | 21.4% / 92.9% | – / – |
| ood_gpt4_para: | 69 / 0 | 0.578 | 0.471 / 0.660 / 0.411 | 1.4% / 24.6% | 5.8% / 24.6% | – / – |
| test | 0 / 971 | – | – / – / – | – / – | – / – | 1.9% / 5.3% |
| test:continuation | 772 / 0 | 0.923 | 0.571 / 0.948 / 0.609 | 13.0% / 75.0% | 23.2% / 75.3% | – / – |
| test:specified | 74 / 0 | 0.967 | 0.855 / 0.988 / 0.523 | 10.8% / 91.9% | 23.0% / 91.9% | – / – |
| test:topical | 61 / 0 | 0.965 | 0.826 / 0.990 / 0.542 | 13.1% / 96.7% | 27.9% / 96.7% | – / – |

### all (1004 AI, 996 clean human, 0 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.907 | 0.854 | 12.0% | 74.6% | – |
| p_lm_features_gpt2 | 0.602 | 0.670 | 2.3% | 7.7% | – |
| p_modernbert | 0.935 | 0.865 | 61.9% | 77.5% | – |
| p_classical_tfidf | 0.586 | 0.676 | 1.6% | 7.2% | – |

Fused at **our** thresholds: 1 % → TPR 22.2%, human FPR 1.9% (attacked humans –); 5 % → TPR 74.8%, human FPR 5.3% (attacked –), F1 0.831.


## raid_slice

**Independence:** modernbert: base checkpoint independent (MAGE only); our fine-tune saw RAID train abstracts from our train split, which this slice excludes; maps_fusion_thresholds: RAID train abstracts were in our training data; this slice keeps abstracts only from sources in our test split, and all other RAID domains, which we never used

**Overlap with our windows:** 749 exact, 870 exact-or-near of 2000 texts; by split {'test': 642, 'adversarial': 217, 'calib': 6, 'train': 5}; 11 excluded from `independent`.


### independent (1480 AI, 249 clean human, 247 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.991 | 0.977 | 82.4% | 97.0% | 82.4% / 97.0% |
| p_lm_features_gpt2 | 0.735 | 0.856 | 33.9% | 52.7% | 33.9% / 52.7% |
| p_modernbert | 0.995 | 0.978 | 94.2% | 97.2% | 94.2% / 97.2% |
| p_classical_tfidf | 0.935 | 0.918 | 65.5% | 79.9% | 65.5% / 79.9% |

Fused at **our** thresholds: 1 % → TPR 94.6%, human FPR 2.0% (attacked humans 5.3%); 5 % → TPR 98.2%, human FPR 8.0% (attacked 9.7%), F1 0.976.


#### by generator

| generator | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| gpt2 | 255 / 0 | 0.989 | 0.800 / 0.996 / 0.874 | 70.6% / 95.3% | 90.2% / 97.3% | – / – |
| human | 0 / 496 | – | – / – / – | – / – | – / – | 3.6% / 8.9% |
| llama-chat | 246 / 0 | 0.998 | 0.881 / 0.998 / 0.981 | 94.3% / 99.2% | 98.8% / 99.2% | – / – |
| mistral | 243 / 0 | 0.986 | 0.624 / 0.993 / 0.888 | 66.3% / 94.7% | 90.9% / 96.7% | – / – |
| mistral-chat | 257 / 0 | 0.996 | 0.833 / 0.996 / 0.975 | 91.8% / 97.3% | 95.3% / 99.2% | – / – |
| mpt | 234 / 0 | 0.991 | 0.535 / 0.996 / 0.925 | 77.8% / 97.4% | 94.4% / 98.3% | – / – |
| mpt-chat | 245 / 0 | 0.994 | 0.694 / 0.996 / 0.977 | 93.1% / 98.4% | 98.0% / 98.8% | – / – |

#### by domain

| domain | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| abstracts | 1480 / 496 | 0.993 | 0.731 / 0.996 / 0.937 | 82.4% / 97.0% | 94.6% / 98.2% | 3.6% / 8.9% |

#### by attack

| attack | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| alternative_spelling | 126 / 24 | 0.997 | 0.663 / 0.999 / 0.964 | 84.9% / 99.2% | 97.6% / 100.0% | 0.0% / 4.2% |
| article_deletion | 140 / 23 | 0.999 | 0.745 / 1.000 / 0.971 | 90.7% / 100.0% | 99.3% / 100.0% | 0.0% / 0.0% |
| homoglyph | 134 / 19 | 0.998 | 0.730 / 1.000 / 0.962 | 89.6% / 99.3% | 98.5% / 100.0% | 5.3% / 21.1% |
| insert_paragraphs | 129 / 31 | 0.997 | 0.810 / 0.999 / 0.950 | 85.3% / 99.2% | 97.7% / 99.2% | 3.2% / 3.2% |
| none | 166 / 249 | 0.991 | 0.762 / 0.995 / 0.927 | 80.7% / 96.4% | 92.8% / 98.2% | 2.0% / 8.0% |
| number | 136 / 23 | 0.995 | 0.672 / 0.998 / 0.936 | 82.4% / 97.1% | 93.4% / 98.5% | 4.3% / 8.7% |
| paraphrase | 126 / 28 | 0.957 | 0.857 / 0.971 / 0.762 | 52.4% / 81.0% | 72.2% / 85.7% | 25.0% / 35.7% |
| perplexity_misspelling | 132 / 23 | 0.997 | 0.713 / 0.999 / 0.965 | 87.1% / 100.0% | 98.5% / 100.0% | 8.7% / 17.4% |
| synonym | 144 / 24 | 0.994 | 0.648 / 0.995 / 0.939 | 77.1% / 97.9% | 96.5% / 98.6% | 0.0% / 0.0% |
| upper_lower | 117 / 26 | 0.996 | 0.661 / 0.998 / 0.958 | 82.9% / 97.4% | 95.7% / 100.0% | 0.0% / 0.0% |
| whitespace | 130 / 26 | 0.998 | 0.775 / 1.000 / 0.965 | 92.3% / 99.2% | 97.7% / 100.0% | 3.8% / 7.7% |

#### by length_band

| length_band | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| 0-100 | 253 / 4 | 0.994 | 0.731 / 0.994 / 0.954 | 84.2% / 96.0% | 93.7% / 98.4% | 0.0% / 0.0% |
| 101-200 | 484 / 368 | 0.993 | 0.693 / 0.995 / 0.946 | 84.1% / 97.1% | 94.6% / 98.1% | 4.3% / 11.1% |
| 201-300 | 281 / 123 | 0.990 | 0.722 / 0.996 / 0.938 | 81.5% / 96.8% | 95.4% / 97.5% | 1.6% / 2.4% |
| 301-400 | 375 / 1 | 0.993 | 0.775 / 0.998 / 0.913 | 79.5% / 97.3% | 93.9% / 98.7% | 0.0% / 0.0% |
| >400 | 87 / 0 | 0.997 | 0.772 / 0.999 / 0.940 | 82.8% / 98.9% | 97.7% / 98.9% | – / – |

#### by subset

| subset | n AI / human | AUROC fused | AUROC gpt2 / mb / tfidf | TPR bench 1% / 5% | TPR ours 1% / 5% | human FPR ours 1% / 5% |
|---|---|---|---|---|---|---|
| (unknown) | 0 / 496 | – | – / – / – | – / – | – / – | 3.6% / 8.9% |
| greedy | 722 / 0 | 0.998 | 0.978 / 0.999 / 0.953 | 88.5% / 99.3% | 98.1% / 100.0% | – / – |
| greedy+rep | 17 / 0 | 0.999 | 0.890 / 1.000 / 0.993 | 94.1% / 100.0% | 100.0% / 100.0% | – / – |
| sampling | 23 / 0 | 0.954 | 0.906 / 0.968 / 0.805 | 60.9% / 78.3% | 69.6% / 87.0% | – / – |
| sampling+rep | 718 / 0 | 0.989 | 0.473 / 0.993 / 0.923 | 76.6% / 95.3% | 91.8% / 96.8% | – / – |

### all (1487 AI, 250 clean human, 250 attacked human)

| score | AUROC | F1 best | TPR @ bench 1% | TPR @ bench 5% | RAID protocol 1% / 5% |
|---|---|---|---|---|---|
| fused | 0.991 | 0.978 | 82.4% | 97.0% | 82.4% / 97.0% |
| p_lm_features_gpt2 | 0.736 | 0.856 | 34.0% | 52.9% | 34.0% / 52.9% |
| p_modernbert | 0.995 | 0.978 | 94.2% | 97.2% | 94.2% / 97.2% |
| p_classical_tfidf | 0.936 | 0.918 | 65.7% | 80.0% | 65.7% / 80.0% |

Fused at **our** thresholds: 1 % → TPR 94.6%, human FPR 2.0% (attacked humans 5.2%); 5 % → TPR 98.3%, human FPR 8.4% (attacked 10.4%), F1 0.976.

