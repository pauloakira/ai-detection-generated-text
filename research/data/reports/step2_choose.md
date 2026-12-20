# Step 2: benchmark-style training data, choosing part only

Rules: docs section 14.9. Passed: **P14**. A is the live model. % flagged as AI at each model's own 1 % point unless stated.

| | A | P13 | P14 | Q13 | Q14 | PS25 | QS25 |
|---|---|---|---|---|---|---|---|
| **polished human** (n 871; must be ≤ 5.0) | 6.7 | 0.9 | 1.8 | 1.6 | 1.4 | 2.2 | 2.0 |
| 95 % interval | 4.9 to 8.4 | 0.3 to 1.5 | 0.9 to 2.7 | 0.8 to 2.5 | 0.7 to 2.2 | 1.3 to 3.1 | 1.0 to 2.8 |
| **edited AI, mean of six kinds** (must be ≥ live + 3) | 46.4 | 53.3 | 57.8 | 57.3 | 54.0 | 54.8 | 55.3 |
| gain over live, 95 % interval | 0.0 to 0.0 | 5.8 to 8.2 | 10.2 to 12.8 | 9.7 to 12.3 | 6.4 to 8.9 | 7.3 to 9.6 | 7.7 to 10.2 |
| edited AI, every model set to the live model's polished-human rate | 46.6 | 68.2 | 70.5 | 70.7 | 69.5 | 65.2 | 66.9 |
| polished human, without the polish limit on the threshold | 6.7 | 0.9 | 1.8 | 1.6 | 1.4 | 2.2 | 2.0 |
| polished human, 5 % point | 25.8 | 9.3 | 12.1 | 6.4 | 9.8 | 10.8 | 7.8 |
| our own polished calibration texts | 22.2 | 0.6 | 0.3 | 0.6 | 1.5 | 0.3 | 0.6 |
| abstract (n 345) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_human (n 861) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_llm (n 804) | 39.2 | 68.7 | 71.8 | 73.1 | 68.8 | 67.3 | 68.9 |
| adversarial_character_word_human (n 871) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_word_llm (n 783) | 51.9 | 65.3 | 67.7 | 69.5 | 66.0 | 65.8 | 66.8 |
| adversarial_word_human (n 871) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_word_llm (n 796) | 23.6 | 42.3 | 48.4 | 48.1 | 39.9 | 40.5 | 40.3 |
| direct_prompt (n 716) | 82.3 | 72.3 | 77.7 | 74.3 | 75.7 | 76.7 | 77.0 |
| paraphrase_back_translation_human (n 865) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| paraphrase_back_translation_llm (n 820) | 11.6 | 15.2 | 18.8 | 19.1 | 17.1 | 17.2 | 16.8 |
| paraphrase_dipper_human (n 869) | 2.9 | 2.2 | 2.6 | 3.3 | 3.3 | 3.2 | 4.0 |
| paraphrase_dipper_llm (n 786) | 79.0 | 73.3 | 77.2 | 77.0 | 74.6 | 76.2 | 76.7 |
| paraphrase_polish_human (n 871) | 6.7 | 0.9 | 1.8 | 1.6 | 1.4 | 2.2 | 2.0 |
| paraphrase_polish_llm (n 805) | 72.9 | 55.0 | 62.9 | 57.1 | 57.6 | 61.7 | 62.1 |
| prompt_SICO (n 799) | 79.6 | 77.2 | 80.6 | 76.6 | 77.1 | 77.1 | 76.2 |
| prompt_few_shot (n 810) | 57.0 | 47.3 | 52.0 | 47.8 | 48.6 | 51.7 | 50.5 |
| polished human by ChatGPT | 8.5 | 0.0 | 0.9 | 0.5 | 0.0 | 0.9 | 0.5 |
| polished human by Claude-instant | 6.2 | 1.0 | 3.4 | 2.4 | 2.4 | 2.4 | 1.4 |
| polished human by Google-PaLM | 4.2 | 0.8 | 1.3 | 1.3 | 1.3 | 2.5 | 2.9 |
| polished human by Llama-2-70b | 8.0 | 1.9 | 1.9 | 2.3 | 1.9 | 2.8 | 2.8 |
| RAID abstracts (choose half), AUROC | 0.9847 | 0.9830 | 0.9830 | 0.9829 | 0.9819 | 0.9825 | 0.9820 |
| RAID AI caught | 85.0 | 84.4 | 85.1 | 84.8 | 83.8 | 85.4 | 85.0 |
| RAID human, 1 % point | 0.4 | 0.4 | 0.9 | 0.4 | 0.4 | 1.3 | 0.4 |
| RAID human, 5 % point | 3.6 | 7.6 | 6.7 | 5.4 | 8.5 | 7.1 | 4.9 |
| passes | no | yes | yes | yes | yes | yes | yes |
