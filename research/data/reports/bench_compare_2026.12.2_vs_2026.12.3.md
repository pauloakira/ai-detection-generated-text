# Benchmarks: calibration 2026.12.2 (fused GPT-2 + ModernBERT + TF-IDF) → 2026.12.3

Old run `full-L4-2026.12.2-20261207-1954`, new run `offline-2026.12.3`. Independent view. Each cell is old → new. `bench` = threshold tuned on the benchmark's own clean humans (oracle); `ours` = the calibration's published 1 % / 5 % operating points. Thresholds: 0.01: 0.9675 → 0.9872, 0.05: 0.7803 → 0.9841.

| benchmark | AUROC fused | TPR @ bench 1% / 5% | ours 1 %: TPR | ours 1 %: human FPR (attacked) | ours 5 %: TPR | ours 5 %: human FPR (attacked) |
|---|---|---|---|---|---|---|
| detectrl | 0.913 → 0.933 | 67.7% / 79.1% → 69.9% / 81.0% | 22.5% → 26.2% | 0.2% → 0.0% (2.6% → 2.3%) | 66.9% → 52.4% | 0.9% → 0.1% (8.6% → 5.2%) |
| mage (not independent) | 0.914 → 0.944 | 14.4% / 73.3% → 61.1% / 77.3% | 23.0% → 30.7% | 1.8% → 0.1% (– → –) | 76.6% → 61.1% | 6.0% → 1.0% (– → –) |
| raid_slice | 0.964 → 0.979 | 81.8% / 92.0% → 83.7% / 92.6% | 34.7% → 46.2% | 0.3% → 0.0% (0.9% → 0.0%) | 86.5% → 77.4% | 1.5% → 0.4% (3.1% → 0.6%) |

ModernBERT alone (old run's `p_modernbert` used the 2026.12.2 ModernBERT map; the ranking is the same in both): AUROC detectrl 0.933 → 0.933; mage 0.944 → 0.944; raid_slice 0.979 → 0.979.


## Weak spots

| benchmark | group | n AI / human | AUROC fused | TPR ours 1 % / 5 % | human FPR ours 1 % / 5 % |
|---|---|---|---|---|---|
| detectrl | attack = paraphrase_back_translation_llm | 3138 / 0 | 0.653 → 0.685 | 4.8% / 13.3% → 1.3% / 6.1% | – / – → – / – |
| detectrl | attack = paraphrase_polish_human | 0 / 1344 | – → – | – / – → – / – | 8.0% / 23.4% → 4.4% / 11.3% |
| detectrl | attack = paraphrase_dipper_human | 0 / 1006 | – → – | – / – → – / – | 1.5% / 8.5% → 0.0% / 1.4% |
| detectrl | subset = Paraphrase_Attacks_Human/paraphrase_attacks_human | 1003 / 1008 | 0.978 → 0.987 | 29.3% / 84.9% → 43.8% / 75.4% | 10.8% / 35.7% → 13.6% / 28.1% |
| detectrl | generator = Claude-instant | 8530 / 0 | 0.849 → 0.883 | 16.8% / 42.6% → 8.1% / 26.7% | – / – → – / – |
| detectrl | length_band = 0-100 | 6038 / 2578 | 0.876 → 0.893 | 33.4% / 68.9% → 22.0% / 47.5% | 4.4% / 11.4% → 2.1% / 4.2% |
| mage | attack = paraphrase_gpt35 | 1599 / 0 | 0.641 → 0.702 | 4.8% / 27.3% → 4.1% / 15.2% | – / – → – / – |
| mage | generator = human_para | 800 / 0 | 0.500 → 0.570 | 0.9% / 10.4% → 0.4% / 3.8% | – / – → – / – |
| mage | length_band = 0-100 | 13033 / 12945 | 0.836 → 0.875 | 24.5% / 68.3% → 15.1% / 45.8% | 3.6% / 11.3% → 0.1% / 1.7% |
| mage | domain = hswag | 3053 / 3272 | 0.882 → 0.942 | 47.8% / 90.8% → 40.5% / 74.5% | 7.7% / 22.2% → 0.2% / 3.2% |
| mage | domain = tldr | 2441 / 2533 | 0.923 → 0.967 | 46.7% / 93.4% → 49.4% / 81.0% | 5.6% / 16.5% → 0.3% / 3.2% |
| raid_slice | attack = paraphrase | 4647 / 876 | 0.961 → 0.974 | 30.5% / 73.2% → 21.9% / 57.1% | 4.6% / 15.1% → 0.2% / 4.7% |
| raid_slice | attack = synonym | 4704 / 856 | 0.952 → 0.963 | 37.3% / 79.0% → 33.2% / 66.8% | 0.0% / 0.2% → 0.0% / 0.0% |
| raid_slice | generator = cohere | 3571 / 0 | 0.908 → 0.933 | 20.5% / 46.5% → 8.6% / 27.8% | – / – → – / – |
| raid_slice | length_band = 0-100 | 8902 / 65 | 0.991 → 0.992 | 57.1% / 90.3% → 48.5% / 77.1% | 0.0% / 1.5% → 0.0% / 0.0% |
| raid_slice | domain = abstracts | 20694 / 3628 | 0.983 → 0.985 | 88.5% / 95.0% → 68.6% / 87.2% | 2.8% / 8.4% → 0.1% / 1.6% |
