# Stage 1: does dropping the rewrites undo 2026.12.5's harm?

Rule: docs section 14.7. Verdict: **confirmed**. % flagged as AI at each model's own 1 % point unless stated.

| | n | A | B | ctrl_s14 | norw_s13 | norw_s14 |
|---|---|---|---|---|---|---|
| polished human | 871 | 6.7 | 18.3 | 19.1 | 12.6 | 13.9 |
| polished human, 5 % point | 871 | 25.8 | 33.1 | 33.6 | 27.0 | 29.0 |
| polished human, where 80 % of unedited AI is caught | 871 | 5.4 | 20.0 | 22.4 | 14.2 | 13.9 |
| edited AI, mean of kinds |  | 46.4 | 40.2 | 46.0 | 43.2 | 50.5 |
| abstract | 345 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_human | 861 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_llm | 804 | 39.2 | 25.5 | 37.1 | 30.2 | 47.1 |
| adversarial_character_word_human | 871 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_character_word_llm | 783 | 51.9 | 38.7 | 52.0 | 46.1 | 59.8 |
| adversarial_word_human | 871 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| adversarial_word_llm | 796 | 23.6 | 21.2 | 24.5 | 24.5 | 30.7 |
| direct_prompt | 716 | 82.3 | 78.4 | 78.4 | 78.6 | 79.9 |
| paraphrase_back_translation_human | 865 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| paraphrase_back_translation_llm | 820 | 11.6 | 6.7 | 9.1 | 8.5 | 12.0 |
| paraphrase_dipper_human | 869 | 2.9 | 3.2 | 4.5 | 3.2 | 5.3 |
| paraphrase_dipper_llm | 786 | 79.0 | 79.0 | 83.1 | 80.5 | 81.9 |
| paraphrase_polish_human | 871 | 6.7 | 18.3 | 19.1 | 12.6 | 13.9 |
| paraphrase_polish_llm | 805 | 72.9 | 69.8 | 70.3 | 69.3 | 71.7 |
| prompt_SICO | 799 | 79.6 | 80.9 | 81.1 | 78.0 | 81.5 |
| prompt_few_shot | 810 | 57.0 | 56.4 | 58.1 | 55.3 | 58.1 |
| polished human by ChatGPT | | 8.5 | 28.0 | 30.3 | 17.5 | 20.4 |
| polished human by Claude-instant | | 6.2 | 18.3 | 16.8 | 9.6 | 12.5 |
| polished human by Google-PaLM | | 4.2 | 8.8 | 8.4 | 7.1 | 7.5 |
| polished human by Llama-2-70b | | 8.0 | 19.2 | 22.1 | 16.9 | 16.0 |

AUROC, unedited AI against polished human: A 0.925, B 0.868, ctrl_s14 0.869, norw_s13 0.891, norw_s14 0.891

```
{
 "verdict": "confirmed",
 "mean_drop": 0.05396096440872561,
 "drops": [
  0.05625717566016075,
  0.051664753157290466
 ],
 "control_minus_live": 0.11997703788748564,
 "explained": 0.44976076555023936,
 "drop_at_80_recall": 0.0711825487944891
}
```
