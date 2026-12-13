# noise30_anchor100_avg_S25 against 2026.12.4

Rules: docs section 13.1. Verdict on the final half: **fail**.

```
{
 "lower": [
  "raid_slice auroc",
  "raid_slice tpr1",
  "detectrl auroc"
 ],
 "better": [],
 "checks": {
  "1 no lower": false,
  "1 one better": false,
  "2 polished": false,
  "3 clean": true
 },
 "pass": false,
 "polished_final": {
  "LIVE": 0.06748466257668712,
  "NEW": 0.06748466257668712
 },
 "polished_both_new": 0.05572755417956656,
 "equal_polish_tpr": {
  "LIVE": 0.7560621549424782,
  "NEW": 0.7572799012904987
 }
}
```

# Final half

## Differences from the first model (paired, 95 % interval)

| set | model | AUROC | | TPR @1% | |
|---|---|---|---|---|---|
| raid_slice:abstracts (final half) | NEW | -0.0022 [-0.0040, -0.0004] | worse | -0.5 pts [-0.9, -0.0] | worse |
| detectrl:arxiv (final half) | NEW | -0.0012 [-0.0044, +0.0022] | no clear difference | +1.7 pts [+0.1, +3.2] | narrow gain (unproven) |

## Benchmarks

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| raid_slice:abstracts | 209 / 10088 | auroc | 0.985 | 0.983 |
| raid_slice:abstracts | 209 / 10088 | tpr@0.01 | 84.3% | 83.8% |
| raid_slice:abstracts | 209 / 10088 | fpr@0.01 | 0.5% | 0.0% |
| raid_slice:abstracts | 209 / 10088 | tpr@0.05 | 92.5% | 92.1% |
| raid_slice:abstracts | 209 / 10088 | fpr@0.05 | 4.3% | 3.8% |
| detectrl:arxiv | 3656 / 3148 | auroc | 0.959 | 0.958 |
| detectrl:arxiv | 3656 / 3148 | tpr@0.01 | 65.0% | 66.7% |
| detectrl:arxiv | 3656 / 3148 | fpr@0.01 | 0.0% | 0.1% |
| detectrl:arxiv | 3656 / 3148 | tpr@0.05 | 78.5% | 80.2% |
| detectrl:arxiv | 3656 / 3148 | fpr@0.05 | 0.8% | 2.2% |
| mage:sci_gen | 2373 / 2183 | auroc | 0.992 | 0.995 |
| mage:sci_gen | 2373 / 2183 | tpr@0.01 | 79.0% | 84.7% |
| mage:sci_gen | 2373 / 2183 | fpr@0.01 | 0.5% | 0.6% |
| mage:sci_gen | 2373 / 2183 | tpr@0.05 | 94.2% | 96.9% |
| mage:sci_gen | 2373 / 2183 | fpr@0.05 | 3.9% | 4.2% |
| mage:pubmed | 200 / 600 | auroc | 0.771 | 0.805 |
| mage:pubmed | 200 / 600 | tpr@0.01 | 31.8% | 33.0% |
| mage:pubmed | 200 / 600 | fpr@0.01 | 0.0% | 0.0% |
| mage:pubmed | 200 / 600 | tpr@0.05 | 43.5% | 44.5% |
| mage:pubmed | 200 / 600 | fpr@0.05 | 6.0% | 2.5% |

## raid_slice:abstracts: humans_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| alternative_spelling | 152 / 0 | fpr@0.01 | 0.7% | 0.7% |
| alternative_spelling | 152 / 0 | fpr@0.05 | 5.9% | 5.9% |
| article_deletion | 133 / 0 | fpr@0.01 | 0.0% | 0.0% |
| article_deletion | 133 / 0 | fpr@0.05 | 0.8% | 0.0% |
| homoglyph | 137 / 0 | fpr@0.01 | 0.7% | 0.7% |
| homoglyph | 137 / 0 | fpr@0.05 | 5.1% | 5.8% |
| insert_paragraphs | 128 / 0 | fpr@0.01 | 0.8% | 0.0% |
| insert_paragraphs | 128 / 0 | fpr@0.05 | 4.7% | 3.9% |
| number | 125 / 0 | fpr@0.01 | 0.0% | 0.0% |
| number | 125 / 0 | fpr@0.05 | 5.6% | 5.6% |
| paraphrase | 133 / 0 | fpr@0.01 | 8.3% | 9.0% |
| paraphrase | 133 / 0 | fpr@0.05 | 27.1% | 23.3% |
| perplexity_misspelling | 131 / 0 | fpr@0.01 | 0.8% | 0.0% |
| perplexity_misspelling | 131 / 0 | fpr@0.05 | 3.1% | 3.8% |
| synonym | 143 / 0 | fpr@0.01 | 0.0% | 0.0% |
| synonym | 143 / 0 | fpr@0.05 | 0.0% | 0.0% |
| upper_lower | 134 / 0 | fpr@0.01 | 0.0% | 0.0% |
| upper_lower | 134 / 0 | fpr@0.05 | 1.5% | 2.2% |
| whitespace | 138 / 0 | fpr@0.01 | 0.0% | 0.0% |
| whitespace | 138 / 0 | fpr@0.05 | 4.3% | 2.9% |
| zero_width_space | 137 / 0 | fpr@0.01 | 0.7% | 0.7% |
| zero_width_space | 137 / 0 | fpr@0.05 | 2.9% | 3.6% |

## raid_slice:abstracts: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| alternative_spelling | 209 / 868 | auroc | 0.984 | 0.983 |
| alternative_spelling | 209 / 868 | tpr@0.01 | 87.1% | 86.8% |
| alternative_spelling | 209 / 868 | fpr@0.01 | 0.5% | 0.0% |
| alternative_spelling | 209 / 868 | tpr@0.05 | 94.0% | 93.0% |
| alternative_spelling | 209 / 868 | fpr@0.05 | 4.3% | 3.8% |
| article_deletion | 209 / 789 | auroc | 0.966 | 0.964 |
| article_deletion | 209 / 789 | tpr@0.01 | 77.3% | 78.2% |
| article_deletion | 209 / 789 | fpr@0.01 | 0.5% | 0.0% |
| article_deletion | 209 / 789 | tpr@0.05 | 85.7% | 85.6% |
| article_deletion | 209 / 789 | fpr@0.05 | 4.3% | 3.8% |
| clean | 209 / 824 | auroc | 0.990 | 0.987 |
| clean | 209 / 824 | tpr@0.01 | 88.5% | 87.1% |
| clean | 209 / 824 | fpr@0.01 | 0.5% | 0.0% |
| clean | 209 / 824 | tpr@0.05 | 95.3% | 94.7% |
| clean | 209 / 824 | fpr@0.05 | 4.3% | 3.8% |
| homoglyph | 209 / 856 | auroc | 0.993 | 0.992 |
| homoglyph | 209 / 856 | tpr@0.01 | 89.0% | 88.6% |
| homoglyph | 209 / 856 | fpr@0.01 | 0.5% | 0.0% |
| homoglyph | 209 / 856 | tpr@0.05 | 96.0% | 95.8% |
| homoglyph | 209 / 856 | fpr@0.05 | 4.3% | 3.8% |
| insert_paragraphs | 209 / 863 | auroc | 0.991 | 0.988 |
| insert_paragraphs | 209 / 863 | tpr@0.01 | 87.9% | 86.4% |
| insert_paragraphs | 209 / 863 | fpr@0.01 | 0.5% | 0.0% |
| insert_paragraphs | 209 / 863 | tpr@0.05 | 94.4% | 94.4% |
| insert_paragraphs | 209 / 863 | fpr@0.05 | 4.3% | 3.8% |
| number | 209 / 799 | auroc | 0.989 | 0.985 |
| number | 209 / 799 | tpr@0.01 | 86.9% | 86.0% |
| number | 209 / 799 | fpr@0.01 | 0.5% | 0.0% |
| number | 209 / 799 | tpr@0.05 | 94.1% | 93.1% |
| number | 209 / 799 | fpr@0.05 | 4.3% | 3.8% |
| paraphrased | 209 / 835 | auroc | 0.980 | 0.977 |
| paraphrased | 209 / 835 | tpr@0.01 | 75.1% | 73.7% |
| paraphrased | 209 / 835 | fpr@0.01 | 0.5% | 0.0% |
| paraphrased | 209 / 835 | tpr@0.05 | 88.1% | 87.4% |
| paraphrased | 209 / 835 | fpr@0.05 | 4.3% | 3.8% |
| perplexity_misspelling | 209 / 867 | auroc | 0.989 | 0.986 |
| perplexity_misspelling | 209 / 867 | tpr@0.01 | 87.4% | 85.9% |
| perplexity_misspelling | 209 / 867 | fpr@0.01 | 0.5% | 0.0% |
| perplexity_misspelling | 209 / 867 | tpr@0.05 | 93.5% | 93.2% |
| perplexity_misspelling | 209 / 867 | fpr@0.05 | 4.3% | 3.8% |
| synonym | 209 / 880 | auroc | 0.974 | 0.966 |
| synonym | 209 / 880 | tpr@0.01 | 74.0% | 75.0% |
| synonym | 209 / 880 | fpr@0.01 | 0.5% | 0.0% |
| synonym | 209 / 880 | tpr@0.05 | 87.5% | 86.4% |
| synonym | 209 / 880 | fpr@0.05 | 4.3% | 3.8% |
| upper_lower | 209 / 839 | auroc | 0.981 | 0.985 |
| upper_lower | 209 / 839 | tpr@0.01 | 82.2% | 85.3% |
| upper_lower | 209 / 839 | fpr@0.01 | 0.5% | 0.0% |
| upper_lower | 209 / 839 | tpr@0.05 | 90.3% | 92.7% |
| upper_lower | 209 / 839 | fpr@0.05 | 4.3% | 3.8% |
| whitespace | 209 / 874 | auroc | 0.991 | 0.989 |
| whitespace | 209 / 874 | tpr@0.01 | 87.8% | 86.4% |
| whitespace | 209 / 874 | fpr@0.01 | 0.5% | 0.0% |
| whitespace | 209 / 874 | tpr@0.05 | 95.2% | 93.2% |
| whitespace | 209 / 874 | fpr@0.05 | 4.3% | 3.8% |
| zero_width_space | 209 / 794 | auroc | 0.991 | 0.992 |
| zero_width_space | 209 / 794 | tpr@0.01 | 87.9% | 86.3% |
| zero_width_space | 209 / 794 | fpr@0.01 | 0.5% | 0.0% |
| zero_width_space | 209 / 794 | tpr@0.05 | 95.5% | 95.3% |
| zero_width_space | 209 / 794 | fpr@0.05 | 4.3% | 3.8% |

## raid_slice:abstracts: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| chatgpt | 209 / 588 | auroc | 1.000 | 1.000 |
| chatgpt | 209 / 588 | tpr@0.01 | 98.1% | 98.8% |
| chatgpt | 209 / 588 | fpr@0.01 | 0.5% | 0.0% |
| chatgpt | 209 / 588 | tpr@0.05 | 100.0% | 100.0% |
| chatgpt | 209 / 588 | fpr@0.05 | 4.3% | 3.8% |
| cohere | 209 / 557 | auroc | 0.946 | 0.947 |
| cohere | 209 / 557 | tpr@0.01 | 44.9% | 45.2% |
| cohere | 209 / 557 | fpr@0.01 | 0.5% | 0.0% |
| cohere | 209 / 557 | tpr@0.05 | 70.7% | 72.0% |
| cohere | 209 / 557 | fpr@0.05 | 4.3% | 3.8% |
| cohere-chat | 209 / 588 | auroc | 0.990 | 0.988 |
| cohere-chat | 209 / 588 | tpr@0.01 | 84.5% | 84.9% |
| cohere-chat | 209 / 588 | fpr@0.01 | 0.5% | 0.0% |
| cohere-chat | 209 / 588 | tpr@0.05 | 92.7% | 93.2% |
| cohere-chat | 209 / 588 | fpr@0.05 | 4.3% | 3.8% |
| gpt2 | 209 / 1206 | auroc | 0.985 | 0.978 |
| gpt2 | 209 / 1206 | tpr@0.01 | 81.7% | 78.9% |
| gpt2 | 209 / 1206 | fpr@0.01 | 0.5% | 0.0% |
| gpt2 | 209 / 1206 | tpr@0.05 | 91.5% | 88.7% |
| gpt2 | 209 / 1206 | fpr@0.05 | 4.3% | 3.8% |
| gpt3 | 209 / 594 | auroc | 0.997 | 0.997 |
| gpt3 | 209 / 594 | tpr@0.01 | 84.0% | 87.0% |
| gpt3 | 209 / 594 | fpr@0.01 | 0.5% | 0.0% |
| gpt3 | 209 / 594 | tpr@0.05 | 97.8% | 97.8% |
| gpt3 | 209 / 594 | fpr@0.05 | 4.3% | 3.8% |
| gpt4 | 209 / 569 | auroc | 0.969 | 0.971 |
| gpt4 | 209 / 569 | tpr@0.01 | 73.8% | 72.8% |
| gpt4 | 209 / 569 | fpr@0.01 | 0.5% | 0.0% |
| gpt4 | 209 / 569 | tpr@0.05 | 85.6% | 87.2% |
| gpt4 | 209 / 569 | fpr@0.05 | 4.3% | 3.8% |
| llama-chat | 209 / 1183 | auroc | 0.998 | 0.999 |
| llama-chat | 209 / 1183 | tpr@0.01 | 97.7% | 98.1% |
| llama-chat | 209 / 1183 | fpr@0.01 | 0.5% | 0.0% |
| llama-chat | 209 / 1183 | tpr@0.05 | 99.0% | 99.5% |
| llama-chat | 209 / 1183 | fpr@0.05 | 4.3% | 3.8% |
| mistral | 209 / 1242 | auroc | 0.967 | 0.957 |
| mistral | 209 / 1242 | tpr@0.01 | 73.7% | 73.1% |
| mistral | 209 / 1242 | fpr@0.01 | 0.5% | 0.0% |
| mistral | 209 / 1242 | tpr@0.05 | 85.8% | 84.8% |
| mistral | 209 / 1242 | fpr@0.05 | 4.3% | 3.8% |
| mistral-chat | 209 / 1200 | auroc | 0.995 | 0.997 |
| mistral-chat | 209 / 1200 | tpr@0.01 | 94.0% | 94.8% |
| mistral-chat | 209 / 1200 | fpr@0.01 | 0.5% | 0.0% |
| mistral-chat | 209 / 1200 | tpr@0.05 | 98.4% | 98.2% |
| mistral-chat | 209 / 1200 | fpr@0.05 | 4.3% | 3.8% |
| mpt | 209 / 1201 | auroc | 0.977 | 0.974 |
| mpt | 209 / 1201 | tpr@0.01 | 79.4% | 76.6% |
| mpt | 209 / 1201 | fpr@0.01 | 0.5% | 0.0% |
| mpt | 209 / 1201 | tpr@0.05 | 88.4% | 87.7% |
| mpt | 209 / 1201 | fpr@0.05 | 4.3% | 3.8% |
| mpt-chat | 209 / 1160 | auroc | 0.999 | 0.998 |
| mpt-chat | 209 / 1160 | tpr@0.01 | 96.6% | 95.9% |
| mpt-chat | 209 / 1160 | fpr@0.01 | 0.5% | 0.0% |
| mpt-chat | 209 / 1160 | tpr@0.05 | 99.4% | 98.5% |
| mpt-chat | 209 / 1160 | fpr@0.05 | 4.3% | 3.8% |

## raid_slice:abstracts: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 5 / 2180 | auroc | 0.992 | 0.977 |
| 0-100 | 5 / 2180 | tpr@0.01 | 84.4% | 83.9% |
| 0-100 | 5 / 2180 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 5 / 2180 | tpr@0.05 | 94.2% | 93.9% |
| 0-100 | 5 / 2180 | fpr@0.05 | 0.0% | 0.0% |
| 101-200 | 166 / 4641 | auroc | 0.985 | 0.985 |
| 101-200 | 166 / 4641 | tpr@0.01 | 85.0% | 85.9% |
| 101-200 | 166 / 4641 | fpr@0.01 | 0.0% | 0.0% |
| 101-200 | 166 / 4641 | tpr@0.05 | 92.8% | 93.1% |
| 101-200 | 166 / 4641 | fpr@0.05 | 4.2% | 4.2% |
| >200 | 38 / 3267 | auroc | 0.982 | 0.977 |
| >200 | 38 / 3267 | tpr@0.01 | 83.1% | 80.9% |
| >200 | 38 / 3267 | fpr@0.01 | 2.6% | 0.0% |
| >200 | 38 / 3267 | tpr@0.05 | 90.8% | 89.4% |
| >200 | 38 / 3267 | fpr@0.05 | 5.3% | 2.6% |

## detectrl:arxiv: humans_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| human, LLM-polished | 163 / 0 | fpr@0.01 | 6.7% | 6.7% |
| human, LLM-polished | 163 / 0 | fpr@0.05 | 23.9% | 17.2% |
| human, back-translated | 151 / 0 | fpr@0.01 | 0.0% | 0.0% |
| human, back-translated | 151 / 0 | fpr@0.05 | 0.0% | 0.0% |
| human, paraphrased (DIPPER) | 126 / 0 | fpr@0.01 | 0.8% | 0.8% |
| human, paraphrased (DIPPER) | 126 / 0 | fpr@0.05 | 17.5% | 11.1% |
| human, perturbed | 491 / 0 | fpr@0.01 | 0.0% | 0.0% |
| human, perturbed | 491 / 0 | fpr@0.05 | 0.0% | 0.0% |
| paraphrase_dipper_llm | 9 / 0 | fpr@0.01 | 66.7% | 66.7% |
| paraphrase_dipper_llm | 9 / 0 | fpr@0.05 | 88.9% | 88.9% |

## detectrl:arxiv: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| LLM-polished | 3656 / 272 | auroc | 0.989 | 0.983 |
| LLM-polished | 3656 / 272 | tpr@0.01 | 81.6% | 77.6% |
| LLM-polished | 3656 / 272 | fpr@0.01 | 0.0% | 0.1% |
| LLM-polished | 3656 / 272 | tpr@0.05 | 92.6% | 92.3% |
| LLM-polished | 3656 / 272 | fpr@0.05 | 0.8% | 2.2% |
| back-translated | 3656 / 272 | auroc | 0.783 | 0.755 |
| back-translated | 3656 / 272 | tpr@0.01 | 12.9% | 13.2% |
| back-translated | 3656 / 272 | fpr@0.01 | 0.0% | 0.1% |
| back-translated | 3656 / 272 | tpr@0.05 | 29.0% | 33.8% |
| back-translated | 3656 / 272 | fpr@0.05 | 0.8% | 2.2% |
| character / word perturbation | 3656 / 792 | auroc | 0.937 | 0.957 |
| character / word perturbation | 3656 / 792 | tpr@0.01 | 43.9% | 59.7% |
| character / word perturbation | 3656 / 792 | fpr@0.01 | 0.0% | 0.1% |
| character / word perturbation | 3656 / 792 | tpr@0.05 | 66.5% | 76.5% |
| character / word perturbation | 3656 / 792 | fpr@0.05 | 0.8% | 2.2% |
| clean | 3656 / 937 | auroc | 0.997 | 0.993 |
| clean | 3656 / 937 | tpr@0.01 | 86.9% | 82.8% |
| clean | 3656 / 937 | fpr@0.01 | 0.0% | 0.1% |
| clean | 3656 / 937 | tpr@0.05 | 93.0% | 91.2% |
| clean | 3656 / 937 | fpr@0.05 | 0.8% | 2.2% |
| paraphrased (DIPPER) | 3656 / 262 | auroc | 0.995 | 0.990 |
| paraphrased (DIPPER) | 3656 / 262 | tpr@0.01 | 79.4% | 74.0% |
| paraphrased (DIPPER) | 3656 / 262 | fpr@0.01 | 0.0% | 0.1% |
| paraphrased (DIPPER) | 3656 / 262 | tpr@0.05 | 90.5% | 90.1% |
| paraphrased (DIPPER) | 3656 / 262 | fpr@0.05 | 0.8% | 2.2% |
| prompt attack | 3656 / 613 | auroc | 0.979 | 0.969 |
| prompt attack | 3656 / 613 | tpr@0.01 | 68.4% | 66.7% |
| prompt attack | 3656 / 613 | fpr@0.01 | 0.0% | 0.1% |
| prompt attack | 3656 / 613 | tpr@0.05 | 82.5% | 79.3% |
| prompt attack | 3656 / 613 | fpr@0.05 | 0.8% | 2.2% |

## detectrl:arxiv: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| ChatGPT | 3656 / 705 | auroc | 0.971 | 0.976 |
| ChatGPT | 3656 / 705 | tpr@0.01 | 73.6% | 83.3% |
| ChatGPT | 3656 / 705 | fpr@0.01 | 0.0% | 0.1% |
| ChatGPT | 3656 / 705 | tpr@0.05 | 85.1% | 90.1% |
| ChatGPT | 3656 / 705 | fpr@0.05 | 0.8% | 2.2% |
| Claude-instant | 3656 / 822 | auroc | 0.896 | 0.892 |
| Claude-instant | 3656 / 822 | tpr@0.01 | 32.5% | 27.3% |
| Claude-instant | 3656 / 822 | fpr@0.01 | 0.0% | 0.1% |
| Claude-instant | 3656 / 822 | tpr@0.05 | 51.3% | 52.8% |
| Claude-instant | 3656 / 822 | fpr@0.05 | 0.8% | 2.2% |
| Google-PaLM | 3656 / 819 | auroc | 0.981 | 0.975 |
| Google-PaLM | 3656 / 819 | tpr@0.01 | 74.0% | 72.5% |
| Google-PaLM | 3656 / 819 | fpr@0.01 | 0.0% | 0.1% |
| Google-PaLM | 3656 / 819 | tpr@0.05 | 86.3% | 86.1% |
| Google-PaLM | 3656 / 819 | fpr@0.05 | 0.8% | 2.2% |
| Llama-2-70b | 3656 / 794 | auroc | 0.992 | 0.992 |
| Llama-2-70b | 3656 / 794 | tpr@0.01 | 81.9% | 87.2% |
| Llama-2-70b | 3656 / 794 | fpr@0.01 | 0.0% | 0.1% |
| Llama-2-70b | 3656 / 794 | tpr@0.05 | 92.9% | 94.0% |
| Llama-2-70b | 3656 / 794 | fpr@0.05 | 0.8% | 2.2% |

## detectrl:arxiv: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 95 / 493 | auroc | 0.947 | 0.923 |
| 0-100 | 95 / 493 | tpr@0.01 | 70.0% | 63.5% |
| 0-100 | 95 / 493 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 95 / 493 | tpr@0.05 | 85.8% | 80.5% |
| 0-100 | 95 / 493 | fpr@0.05 | 6.3% | 12.6% |
| 101-200 | 2701 / 2105 | auroc | 0.953 | 0.953 |
| 101-200 | 2701 / 2105 | tpr@0.01 | 63.1% | 65.4% |
| 101-200 | 2701 / 2105 | fpr@0.01 | 0.0% | 0.1% |
| 101-200 | 2701 / 2105 | tpr@0.05 | 77.1% | 79.8% |
| 101-200 | 2701 / 2105 | fpr@0.05 | 0.8% | 2.5% |
| >200 | 860 / 550 | auroc | 0.967 | 0.970 |
| >200 | 860 / 550 | tpr@0.01 | 67.6% | 74.5% |
| >200 | 860 / 550 | fpr@0.01 | 0.0% | 0.0% |
| >200 | 860 / 550 | tpr@0.05 | 77.6% | 81.8% |
| >200 | 860 / 550 | fpr@0.05 | 0.0% | 0.0% |

## mage:sci_gen: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| clean | 2373 / 2183 | auroc | 0.992 | 0.995 |
| clean | 2373 / 2183 | tpr@0.01 | 79.0% | 84.7% |
| clean | 2373 / 2183 | fpr@0.01 | 0.5% | 0.6% |
| clean | 2373 / 2183 | tpr@0.05 | 94.2% | 96.9% |
| clean | 2373 / 2183 | fpr@0.05 | 3.9% | 4.2% |

## mage:sci_gen: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 13B | 2373 / 80 | auroc | 0.992 | 0.990 |
| 13B | 2373 / 80 | tpr@0.01 | 77.5% | 81.2% |
| 13B | 2373 / 80 | fpr@0.01 | 0.5% | 0.6% |
| 13B | 2373 / 80 | tpr@0.05 | 90.0% | 92.5% |
| 13B | 2373 / 80 | fpr@0.05 | 3.9% | 4.2% |
| 30B | 2373 / 91 | auroc | 0.982 | 0.985 |
| 30B | 2373 / 91 | tpr@0.01 | 64.8% | 71.4% |
| 30B | 2373 / 91 | fpr@0.01 | 0.5% | 0.6% |
| 30B | 2373 / 91 | tpr@0.05 | 89.0% | 93.4% |
| 30B | 2373 / 91 | fpr@0.05 | 3.9% | 4.2% |
| 65B | 2373 / 92 | auroc | 0.988 | 0.990 |
| 65B | 2373 / 92 | tpr@0.01 | 69.6% | 75.0% |
| 65B | 2373 / 92 | fpr@0.01 | 0.5% | 0.6% |
| 65B | 2373 / 92 | tpr@0.05 | 88.0% | 92.4% |
| 65B | 2373 / 92 | fpr@0.05 | 3.9% | 4.2% |
| 7B | 2373 / 88 | auroc | 0.993 | 0.995 |
| 7B | 2373 / 88 | tpr@0.01 | 79.5% | 84.1% |
| 7B | 2373 / 88 | fpr@0.01 | 0.5% | 0.6% |
| 7B | 2373 / 88 | tpr@0.05 | 95.5% | 97.7% |
| 7B | 2373 / 88 | fpr@0.05 | 3.9% | 4.2% |
| GLM130B | 2373 / 75 | auroc | 0.994 | 0.992 |
| GLM130B | 2373 / 75 | tpr@0.01 | 77.3% | 84.0% |
| GLM130B | 2373 / 75 | fpr@0.01 | 0.5% | 0.6% |
| GLM130B | 2373 / 75 | tpr@0.05 | 96.0% | 96.0% |
| GLM130B | 2373 / 75 | fpr@0.05 | 3.9% | 4.2% |
| bloom_7b | 2373 / 64 | auroc | 0.999 | 1.000 |
| bloom_7b | 2373 / 64 | tpr@0.01 | 96.9% | 100.0% |
| bloom_7b | 2373 / 64 | fpr@0.01 | 0.5% | 0.6% |
| bloom_7b | 2373 / 64 | tpr@0.05 | 100.0% | 100.0% |
| bloom_7b | 2373 / 64 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_base | 2373 / 87 | auroc | 0.989 | 0.993 |
| flan_t5_base | 2373 / 87 | tpr@0.01 | 64.4% | 74.7% |
| flan_t5_base | 2373 / 87 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_base | 2373 / 87 | tpr@0.05 | 93.1% | 96.6% |
| flan_t5_base | 2373 / 87 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_large | 2373 / 88 | auroc | 0.987 | 0.990 |
| flan_t5_large | 2373 / 88 | tpr@0.01 | 58.0% | 61.4% |
| flan_t5_large | 2373 / 88 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_large | 2373 / 88 | tpr@0.05 | 88.6% | 96.6% |
| flan_t5_large | 2373 / 88 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_small | 2373 / 87 | auroc | 0.985 | 0.991 |
| flan_t5_small | 2373 / 87 | tpr@0.01 | 54.0% | 71.3% |
| flan_t5_small | 2373 / 87 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_small | 2373 / 87 | tpr@0.05 | 87.4% | 93.1% |
| flan_t5_small | 2373 / 87 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_xl | 2373 / 80 | auroc | 0.977 | 0.986 |
| flan_t5_xl | 2373 / 80 | tpr@0.01 | 50.0% | 62.5% |
| flan_t5_xl | 2373 / 80 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_xl | 2373 / 80 | tpr@0.05 | 82.5% | 92.5% |
| flan_t5_xl | 2373 / 80 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_xxl | 2373 / 90 | auroc | 0.996 | 0.998 |
| flan_t5_xxl | 2373 / 90 | tpr@0.01 | 80.0% | 91.1% |
| flan_t5_xxl | 2373 / 90 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_xxl | 2373 / 90 | tpr@0.05 | 96.7% | 100.0% |
| flan_t5_xxl | 2373 / 90 | fpr@0.05 | 3.9% | 4.2% |
| gpt-3.5-trubo | 2373 / 94 | auroc | 0.999 | 0.998 |
| gpt-3.5-trubo | 2373 / 94 | tpr@0.01 | 94.7% | 95.7% |
| gpt-3.5-trubo | 2373 / 94 | fpr@0.01 | 0.5% | 0.6% |
| gpt-3.5-trubo | 2373 / 94 | tpr@0.05 | 98.9% | 98.9% |
| gpt-3.5-trubo | 2373 / 94 | fpr@0.05 | 3.9% | 4.2% |
| gpt_j | 2373 / 54 | auroc | 0.999 | 1.000 |
| gpt_j | 2373 / 54 | tpr@0.01 | 94.4% | 98.1% |
| gpt_j | 2373 / 54 | fpr@0.01 | 0.5% | 0.6% |
| gpt_j | 2373 / 54 | tpr@0.05 | 100.0% | 100.0% |
| gpt_j | 2373 / 54 | fpr@0.05 | 3.9% | 4.2% |
| gpt_neox | 2373 / 36 | auroc | 0.999 | 0.999 |
| gpt_neox | 2373 / 36 | tpr@0.01 | 88.9% | 94.4% |
| gpt_neox | 2373 / 36 | fpr@0.01 | 0.5% | 0.6% |
| gpt_neox | 2373 / 36 | tpr@0.05 | 100.0% | 100.0% |
| gpt_neox | 2373 / 36 | fpr@0.05 | 3.9% | 4.2% |
| opt_1.3b | 2373 / 84 | auroc | 0.995 | 0.995 |
| opt_1.3b | 2373 / 84 | tpr@0.01 | 89.3% | 92.9% |
| opt_1.3b | 2373 / 84 | fpr@0.01 | 0.5% | 0.6% |
| opt_1.3b | 2373 / 84 | tpr@0.05 | 96.4% | 97.6% |
| opt_1.3b | 2373 / 84 | fpr@0.05 | 3.9% | 4.2% |
| opt_125m | 2373 / 77 | auroc | 0.973 | 0.991 |
| opt_125m | 2373 / 77 | tpr@0.01 | 67.5% | 75.3% |
| opt_125m | 2373 / 77 | fpr@0.01 | 0.5% | 0.6% |
| opt_125m | 2373 / 77 | tpr@0.05 | 84.4% | 93.5% |
| opt_125m | 2373 / 77 | fpr@0.05 | 3.9% | 4.2% |
| opt_13b | 2373 / 74 | auroc | 0.999 | 0.999 |
| opt_13b | 2373 / 74 | tpr@0.01 | 94.6% | 95.9% |
| opt_13b | 2373 / 74 | fpr@0.01 | 0.5% | 0.6% |
| opt_13b | 2373 / 74 | tpr@0.05 | 98.6% | 98.6% |
| opt_13b | 2373 / 74 | fpr@0.05 | 3.9% | 4.2% |
| opt_2.7b | 2373 / 85 | auroc | 0.999 | 0.999 |
| opt_2.7b | 2373 / 85 | tpr@0.01 | 96.5% | 96.5% |
| opt_2.7b | 2373 / 85 | fpr@0.01 | 0.5% | 0.6% |
| opt_2.7b | 2373 / 85 | tpr@0.05 | 98.8% | 98.8% |
| opt_2.7b | 2373 / 85 | fpr@0.05 | 3.9% | 4.2% |
| opt_30b | 2373 / 85 | auroc | 1.000 | 1.000 |
| opt_30b | 2373 / 85 | tpr@0.01 | 98.8% | 98.8% |
| opt_30b | 2373 / 85 | fpr@0.01 | 0.5% | 0.6% |
| opt_30b | 2373 / 85 | tpr@0.05 | 100.0% | 100.0% |
| opt_30b | 2373 / 85 | fpr@0.05 | 3.9% | 4.2% |
| opt_350m | 2373 / 82 | auroc | 0.998 | 0.999 |
| opt_350m | 2373 / 82 | tpr@0.01 | 90.2% | 95.1% |
| opt_350m | 2373 / 82 | fpr@0.01 | 0.5% | 0.6% |
| opt_350m | 2373 / 82 | tpr@0.05 | 98.8% | 100.0% |
| opt_350m | 2373 / 82 | fpr@0.05 | 3.9% | 4.2% |
| opt_6.7b | 2373 / 84 | auroc | 0.995 | 0.997 |
| opt_6.7b | 2373 / 84 | tpr@0.01 | 83.3% | 91.7% |
| opt_6.7b | 2373 / 84 | fpr@0.01 | 0.5% | 0.6% |
| opt_6.7b | 2373 / 84 | tpr@0.05 | 96.4% | 97.6% |
| opt_6.7b | 2373 / 84 | fpr@0.05 | 3.9% | 4.2% |
| opt_iml_30b | 2373 / 86 | auroc | 0.996 | 0.997 |
| opt_iml_30b | 2373 / 86 | tpr@0.01 | 88.4% | 87.2% |
| opt_iml_30b | 2373 / 86 | fpr@0.01 | 0.5% | 0.6% |
| opt_iml_30b | 2373 / 86 | tpr@0.05 | 96.5% | 97.7% |
| opt_iml_30b | 2373 / 86 | fpr@0.05 | 3.9% | 4.2% |
| opt_iml_max_1.3b | 2373 / 92 | auroc | 0.992 | 0.993 |
| opt_iml_max_1.3b | 2373 / 92 | tpr@0.01 | 80.4% | 87.0% |
| opt_iml_max_1.3b | 2373 / 92 | fpr@0.01 | 0.5% | 0.6% |
| opt_iml_max_1.3b | 2373 / 92 | tpr@0.05 | 90.2% | 95.7% |
| opt_iml_max_1.3b | 2373 / 92 | fpr@0.05 | 3.9% | 4.2% |
| t0_11b | 2373 / 89 | auroc | 0.993 | 0.994 |
| t0_11b | 2373 / 89 | tpr@0.01 | 71.9% | 78.7% |
| t0_11b | 2373 / 89 | fpr@0.01 | 0.5% | 0.6% |
| t0_11b | 2373 / 89 | tpr@0.05 | 95.5% | 95.5% |
| t0_11b | 2373 / 89 | fpr@0.05 | 3.9% | 4.2% |
| t0_3b | 2373 / 90 | auroc | 0.993 | 0.995 |
| t0_3b | 2373 / 90 | tpr@0.01 | 71.1% | 78.9% |
| t0_3b | 2373 / 90 | fpr@0.01 | 0.5% | 0.6% |
| t0_3b | 2373 / 90 | tpr@0.05 | 95.6% | 97.8% |
| t0_3b | 2373 / 90 | fpr@0.05 | 3.9% | 4.2% |
| text-davinci-002 | 2373 / 58 | auroc | 0.989 | 0.995 |
| text-davinci-002 | 2373 / 58 | tpr@0.01 | 69.0% | 81.0% |
| text-davinci-002 | 2373 / 58 | fpr@0.01 | 0.5% | 0.6% |
| text-davinci-002 | 2373 / 58 | tpr@0.05 | 93.1% | 98.3% |
| text-davinci-002 | 2373 / 58 | fpr@0.05 | 3.9% | 4.2% |
| text-davinci-003 | 2373 / 91 | auroc | 0.999 | 1.000 |
| text-davinci-003 | 2373 / 91 | tpr@0.01 | 95.6% | 97.8% |
| text-davinci-003 | 2373 / 91 | fpr@0.01 | 0.5% | 0.6% |
| text-davinci-003 | 2373 / 91 | tpr@0.05 | 100.0% | 100.0% |
| text-davinci-003 | 2373 / 91 | fpr@0.05 | 3.9% | 4.2% |

## mage:sci_gen: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 291 / 745 | auroc | 0.962 | 0.973 |
| 0-100 | 291 / 745 | tpr@0.01 | 61.7% | 71.0% |
| 0-100 | 291 / 745 | fpr@0.01 | 1.7% | 1.4% |
| 0-100 | 291 / 745 | tpr@0.05 | 90.1% | 93.7% |
| 0-100 | 291 / 745 | fpr@0.05 | 12.7% | 13.7% |
| 101-200 | 1566 / 606 | auroc | 0.995 | 0.995 |
| 101-200 | 1566 / 606 | tpr@0.01 | 83.8% | 88.1% |
| 101-200 | 1566 / 606 | fpr@0.01 | 0.4% | 0.6% |
| 101-200 | 1566 / 606 | tpr@0.05 | 95.4% | 97.9% |
| 101-200 | 1566 / 606 | fpr@0.05 | 3.2% | 3.6% |
| >200 | 516 / 832 | auroc | 0.998 | 1.000 |
| >200 | 516 / 832 | tpr@0.01 | 91.0% | 94.6% |
| >200 | 516 / 832 | fpr@0.01 | 0.0% | 0.2% |
| >200 | 516 / 832 | tpr@0.05 | 97.1% | 99.2% |
| >200 | 516 / 832 | fpr@0.05 | 1.0% | 0.8% |

## mage:pubmed: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| clean | 200 / 200 | auroc | 0.980 | 0.995 |
| clean | 200 / 200 | tpr@0.01 | 75.5% | 80.0% |
| clean | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| clean | 200 / 200 | tpr@0.05 | 89.5% | 93.5% |
| clean | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| paraphrased (GPT-3.5) | 200 / 400 | auroc | 0.667 | 0.710 |
| paraphrased (GPT-3.5) | 200 / 400 | tpr@0.01 | 10.0% | 9.5% |
| paraphrased (GPT-3.5) | 200 / 400 | fpr@0.01 | 0.0% | 0.0% |
| paraphrased (GPT-3.5) | 200 / 400 | tpr@0.05 | 20.5% | 20.0% |
| paraphrased (GPT-3.5) | 200 / 400 | fpr@0.05 | 6.0% | 2.5% |

## mage:pubmed: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| gpt4 | 200 / 200 | auroc | 0.980 | 0.995 |
| gpt4 | 200 / 200 | tpr@0.01 | 75.5% | 80.0% |
| gpt4 | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| gpt4 | 200 / 200 | tpr@0.05 | 89.5% | 93.5% |
| gpt4 | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| gpt4_para | 200 / 200 | auroc | 0.807 | 0.865 |
| gpt4_para | 200 / 200 | tpr@0.01 | 18.5% | 17.5% |
| gpt4_para | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| gpt4_para | 200 / 200 | tpr@0.05 | 35.5% | 36.5% |
| gpt4_para | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| human_para | 200 / 200 | auroc | 0.526 | 0.554 |
| human_para | 200 / 200 | tpr@0.01 | 1.5% | 1.5% |
| human_para | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| human_para | 200 / 200 | tpr@0.05 | 5.5% | 3.5% |
| human_para | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |

## mage:pubmed: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 3 / 74 | auroc | 1.000 | 1.000 |
| 0-100 | 3 / 74 | tpr@0.01 | 52.7% | 44.6% |
| 0-100 | 3 / 74 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 3 / 74 | tpr@0.05 | 70.3% | 68.9% |
| 0-100 | 3 / 74 | fpr@0.05 | 0.0% | 0.0% |
| 101-200 | 197 / 361 | auroc | 0.703 | 0.734 |
| 101-200 | 197 / 361 | tpr@0.01 | 24.7% | 26.9% |
| 101-200 | 197 / 361 | fpr@0.01 | 0.0% | 0.0% |
| 101-200 | 197 / 361 | tpr@0.05 | 34.1% | 34.9% |
| 101-200 | 197 / 361 | fpr@0.05 | 6.1% | 2.5% |
| >200 | 0 / 165 | tpr@0.01 | 38.2% | 41.2% |
| >200 | 0 / 165 | tpr@0.05 | 52.1% | 54.5% |

## Our held-out academic text

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| in-domain test (academic) | 6278 / 7476 | auroc | 0.998 | 0.995 |
| in-domain test (academic) | 6278 / 7476 | tpr@0.01 | 87.8% | 86.7% |
| in-domain test (academic) | 6278 / 7476 | fpr@0.01 | 0.1% | 0.3% |
| in-domain test (academic) | 6278 / 7476 | tpr@0.05 | 95.3% | 94.0% |
| in-domain test (academic) | 6278 / 7476 | fpr@0.05 | 0.9% | 1.6% |
| unseen domain (academic, held-out half) | 1384 / 1124 | auroc | 1.000 | 0.996 |
| unseen domain (academic, held-out half) | 1384 / 1124 | tpr@0.01 | 90.8% | 80.6% |
| unseen domain (academic, held-out half) | 1384 / 1124 | fpr@0.01 | 0.0% | 0.1% |
| unseen domain (academic, held-out half) | 1384 / 1124 | tpr@0.05 | 96.4% | 86.8% |
| unseen domain (academic, held-out half) | 1384 / 1124 | fpr@0.05 | 0.1% | 0.4% |
| unseen generator (academic) | 6278 / 5438 | auroc | 0.998 | 0.996 |
| unseen generator (academic) | 6278 / 5438 | tpr@0.01 | 91.1% | 88.3% |
| unseen generator (academic) | 6278 / 5438 | fpr@0.01 | 0.1% | 0.3% |
| unseen generator (academic) | 6278 / 5438 | tpr@0.05 | 96.2% | 94.4% |
| unseen generator (academic) | 6278 / 5438 | fpr@0.05 | 0.9% | 1.6% |
| adversarial (academic), all | 6278 / 10431 | auroc | 0.984 | 0.976 |
| adversarial (academic), all | 6278 / 10431 | tpr@0.01 | 76.6% | 75.9% |
| adversarial (academic), all | 6278 / 10431 | fpr@0.01 | 0.1% | 0.3% |
| adversarial (academic), all | 6278 / 10431 | tpr@0.05 | 85.5% | 84.7% |
| adversarial (academic), all | 6278 / 10431 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: article_deletion | 6278 / 1034 | auroc | 0.993 | 0.990 |
| adversarial: article_deletion | 6278 / 1034 | tpr@0.01 | 79.2% | 78.8% |
| adversarial: article_deletion | 6278 / 1034 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: article_deletion | 6278 / 1034 | tpr@0.05 | 87.0% | 87.8% |
| adversarial: article_deletion | 6278 / 1034 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: homoglyph | 6278 / 1051 | auroc | 0.998 | 0.995 |
| adversarial: homoglyph | 6278 / 1051 | tpr@0.01 | 87.2% | 86.3% |
| adversarial: homoglyph | 6278 / 1051 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: homoglyph | 6278 / 1051 | tpr@0.05 | 94.1% | 93.5% |
| adversarial: homoglyph | 6278 / 1051 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: llm_polishing | 6278 / 1034 | auroc | 1.000 | 0.999 |
| adversarial: llm_polishing | 6278 / 1034 | tpr@0.01 | 97.2% | 95.5% |
| adversarial: llm_polishing | 6278 / 1034 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: llm_polishing | 6278 / 1034 | tpr@0.05 | 99.6% | 98.3% |
| adversarial: llm_polishing | 6278 / 1034 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: paraphrase | 6278 / 1025 | auroc | 0.995 | 0.989 |
| adversarial: paraphrase | 6278 / 1025 | tpr@0.01 | 74.1% | 70.9% |
| adversarial: paraphrase | 6278 / 1025 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: paraphrase | 6278 / 1025 | tpr@0.05 | 88.7% | 86.6% |
| adversarial: paraphrase | 6278 / 1025 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: paraphrase_decoder | 6278 / 1000 | auroc | 0.866 | 0.816 |
| adversarial: paraphrase_decoder | 6278 / 1000 | tpr@0.01 | 11.2% | 10.0% |
| adversarial: paraphrase_decoder | 6278 / 1000 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: paraphrase_decoder | 6278 / 1000 | tpr@0.05 | 24.6% | 20.4% |
| adversarial: paraphrase_decoder | 6278 / 1000 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: perplexity_misspelling | 6278 / 1058 | auroc | 0.997 | 0.995 |
| adversarial: perplexity_misspelling | 6278 / 1058 | tpr@0.01 | 85.3% | 84.6% |
| adversarial: perplexity_misspelling | 6278 / 1058 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: perplexity_misspelling | 6278 / 1058 | tpr@0.05 | 93.6% | 93.2% |
| adversarial: perplexity_misspelling | 6278 / 1058 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: synonym | 6278 / 1056 | auroc | 0.993 | 0.988 |
| adversarial: synonym | 6278 / 1056 | tpr@0.01 | 73.5% | 73.3% |
| adversarial: synonym | 6278 / 1056 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: synonym | 6278 / 1056 | tpr@0.05 | 86.7% | 85.2% |
| adversarial: synonym | 6278 / 1056 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: upper_lower | 6278 / 1063 | auroc | 0.995 | 0.995 |
| adversarial: upper_lower | 6278 / 1063 | tpr@0.01 | 82.5% | 85.1% |
| adversarial: upper_lower | 6278 / 1063 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: upper_lower | 6278 / 1063 | tpr@0.05 | 90.2% | 91.9% |
| adversarial: upper_lower | 6278 / 1063 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: whitespace | 6278 / 1055 | auroc | 0.997 | 0.995 |
| adversarial: whitespace | 6278 / 1055 | tpr@0.01 | 85.6% | 85.0% |
| adversarial: whitespace | 6278 / 1055 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: whitespace | 6278 / 1055 | tpr@0.05 | 93.4% | 93.0% |
| adversarial: whitespace | 6278 / 1055 | fpr@0.05 | 0.9% | 1.6% |
| adversarial: zero_width_space | 6278 / 1055 | auroc | 0.998 | 0.996 |
| adversarial: zero_width_space | 6278 / 1055 | tpr@0.01 | 87.1% | 86.2% |
| adversarial: zero_width_space | 6278 / 1055 | fpr@0.01 | 0.1% | 0.3% |
| adversarial: zero_width_space | 6278 / 1055 | tpr@0.05 | 94.0% | 94.0% |
| adversarial: zero_width_space | 6278 / 1055 | fpr@0.05 | 0.9% | 1.6% |
| adversarial humans: human | 3633 / 0 | fpr@0.01 | 0.3% | 0.2% |
| adversarial humans: human | 3633 / 0 | fpr@0.05 | 3.0% | 3.5% |
| in-domain test, 0-100 words | 116 / 1303 | auroc | 0.981 | 0.975 |
| in-domain test, 0-100 words | 116 / 1303 | tpr@0.01 | 83.3% | 82.4% |
| in-domain test, 0-100 words | 116 / 1303 | fpr@0.01 | 0.9% | 0.9% |
| in-domain test, 0-100 words | 116 / 1303 | tpr@0.05 | 94.9% | 93.9% |
| in-domain test, 0-100 words | 116 / 1303 | fpr@0.05 | 10.3% | 13.8% |
| in-domain test, 101-200 words | 1259 / 2517 | auroc | 0.993 | 0.991 |
| in-domain test, 101-200 words | 1259 / 2517 | tpr@0.01 | 87.8% | 87.2% |
| in-domain test, 101-200 words | 1259 / 2517 | fpr@0.01 | 0.3% | 0.4% |
| in-domain test, 101-200 words | 1259 / 2517 | tpr@0.05 | 95.1% | 94.5% |
| in-domain test, 101-200 words | 1259 / 2517 | fpr@0.05 | 2.9% | 3.4% |
| in-domain test, 201-300 words | 720 / 898 | auroc | 0.997 | 0.996 |
| in-domain test, 201-300 words | 720 / 898 | tpr@0.01 | 86.2% | 84.1% |
| in-domain test, 201-300 words | 720 / 898 | fpr@0.01 | 0.1% | 0.1% |
| in-domain test, 201-300 words | 720 / 898 | tpr@0.05 | 93.2% | 91.4% |
| in-domain test, 201-300 words | 720 / 898 | fpr@0.05 | 0.6% | 0.6% |
| in-domain test, >300 words | 4183 / 2758 | auroc | 0.999 | 0.997 |
| in-domain test, >300 words | 4183 / 2758 | tpr@0.01 | 90.4% | 88.9% |
| in-domain test, >300 words | 4183 / 2758 | fpr@0.01 | 0.0% | 0.2% |
| in-domain test, >300 words | 4183 / 2758 | tpr@0.05 | 96.3% | 94.3% |
| in-domain test, >300 words | 4183 / 2758 | fpr@0.05 | 0.0% | 0.9% |
| held-out academic humans: mage | 965 / 0 | fpr@0.01 | 0.4% | 0.5% |
| held-out academic humans: mage | 965 / 0 | fpr@0.05 | 3.1% | 4.1% |
| held-out academic humans: pes2o | 5302 / 0 | fpr@0.01 | 0.0% | 0.2% |
| held-out academic humans: pes2o | 5302 / 0 | fpr@0.05 | 0.1% | 0.8% |
| held-out academic humans: raid | 435 / 0 | fpr@0.01 | 0.5% | 0.2% |
| held-out academic humans: raid | 435 / 0 | fpr@0.05 | 4.8% | 4.6% |
| held-out academic humans: theses_fr | 960 / 0 | fpr@0.01 | 0.0% | 0.1% |
| held-out academic humans: theses_fr | 960 / 0 | fpr@0.05 | 0.2% | 0.3% |

## Non-academic humans (out of scope)

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| informal humans (test) | 303 / 0 | fpr@0.01 | 0.7% | 0.3% |
| informal humans (test) | 303 / 0 | fpr@0.05 | 2.3% | 2.0% |
| unseen-domain non-academic humans | 1174 / 0 | fpr@0.01 | 3.6% | 5.9% |
| unseen-domain non-academic humans | 1174 / 0 | fpr@0.05 | 8.6% | 16.9% |

# Both halves (the choose half was used to pick)

## Benchmarks

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| raid_slice:abstracts | 433 / 20694 | auroc | 0.985 | 0.982 |
| raid_slice:abstracts | 433 / 20694 | tpr@0.01 | 84.6% | 84.0% |
| raid_slice:abstracts | 433 / 20694 | fpr@0.01 | 0.5% | 0.2% |
| raid_slice:abstracts | 433 / 20694 | tpr@0.05 | 92.7% | 92.1% |
| raid_slice:abstracts | 433 / 20694 | fpr@0.05 | 4.8% | 4.6% |
| detectrl:arxiv | 7296 / 6532 | auroc | 0.953 | 0.953 |
| detectrl:arxiv | 7296 / 6532 | tpr@0.01 | 61.8% | 65.5% |
| detectrl:arxiv | 7296 / 6532 | fpr@0.01 | 0.0% | 0.1% |
| detectrl:arxiv | 7296 / 6532 | tpr@0.05 | 77.4% | 79.5% |
| detectrl:arxiv | 7296 / 6532 | fpr@0.05 | 0.7% | 1.7% |
| mage:sci_gen | 2373 / 2183 | auroc | 0.992 | 0.995 |
| mage:sci_gen | 2373 / 2183 | tpr@0.01 | 79.0% | 84.7% |
| mage:sci_gen | 2373 / 2183 | fpr@0.01 | 0.5% | 0.6% |
| mage:sci_gen | 2373 / 2183 | tpr@0.05 | 94.2% | 96.9% |
| mage:sci_gen | 2373 / 2183 | fpr@0.05 | 3.9% | 4.2% |
| mage:pubmed | 200 / 600 | auroc | 0.771 | 0.805 |
| mage:pubmed | 200 / 600 | tpr@0.01 | 31.8% | 33.0% |
| mage:pubmed | 200 / 600 | fpr@0.01 | 0.0% | 0.0% |
| mage:pubmed | 200 / 600 | tpr@0.05 | 43.5% | 44.5% |
| mage:pubmed | 200 / 600 | fpr@0.05 | 6.0% | 2.5% |

## raid_slice:abstracts: humans_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| alternative_spelling | 268 / 0 | fpr@0.01 | 0.4% | 0.4% |
| alternative_spelling | 268 / 0 | fpr@0.05 | 4.5% | 4.1% |
| article_deletion | 276 / 0 | fpr@0.01 | 0.0% | 0.0% |
| article_deletion | 276 / 0 | fpr@0.05 | 0.7% | 0.0% |
| homoglyph | 285 / 0 | fpr@0.01 | 0.7% | 0.7% |
| homoglyph | 285 / 0 | fpr@0.05 | 5.6% | 6.3% |
| insert_paragraphs | 279 / 0 | fpr@0.01 | 0.4% | 0.0% |
| insert_paragraphs | 279 / 0 | fpr@0.05 | 4.7% | 3.9% |
| number | 266 / 0 | fpr@0.01 | 0.4% | 0.4% |
| number | 266 / 0 | fpr@0.05 | 5.3% | 6.4% |
| paraphrase | 277 / 0 | fpr@0.01 | 9.7% | 9.4% |
| paraphrase | 277 / 0 | fpr@0.05 | 28.9% | 25.6% |
| perplexity_misspelling | 281 / 0 | fpr@0.01 | 0.7% | 0.4% |
| perplexity_misspelling | 281 / 0 | fpr@0.05 | 3.6% | 4.3% |
| synonym | 290 / 0 | fpr@0.01 | 0.0% | 0.0% |
| synonym | 290 / 0 | fpr@0.05 | 0.0% | 0.3% |
| upper_lower | 285 / 0 | fpr@0.01 | 0.0% | 0.0% |
| upper_lower | 285 / 0 | fpr@0.05 | 2.1% | 4.6% |
| whitespace | 287 / 0 | fpr@0.01 | 0.0% | 0.0% |
| whitespace | 287 / 0 | fpr@0.05 | 4.5% | 4.5% |
| zero_width_space | 273 / 0 | fpr@0.01 | 0.7% | 0.7% |
| zero_width_space | 273 / 0 | fpr@0.05 | 5.9% | 6.2% |

## raid_slice:abstracts: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| alternative_spelling | 433 / 1797 | auroc | 0.986 | 0.984 |
| alternative_spelling | 433 / 1797 | tpr@0.01 | 86.6% | 85.3% |
| alternative_spelling | 433 / 1797 | fpr@0.01 | 0.5% | 0.2% |
| alternative_spelling | 433 / 1797 | tpr@0.05 | 94.0% | 92.7% |
| alternative_spelling | 433 / 1797 | fpr@0.05 | 4.8% | 4.6% |
| article_deletion | 433 / 1605 | auroc | 0.970 | 0.969 |
| article_deletion | 433 / 1605 | tpr@0.01 | 80.0% | 81.0% |
| article_deletion | 433 / 1605 | fpr@0.01 | 0.5% | 0.2% |
| article_deletion | 433 / 1605 | tpr@0.05 | 87.9% | 87.7% |
| article_deletion | 433 / 1605 | fpr@0.05 | 4.8% | 4.6% |
| clean | 433 / 1696 | auroc | 0.990 | 0.988 |
| clean | 433 / 1696 | tpr@0.01 | 88.9% | 87.7% |
| clean | 433 / 1696 | fpr@0.01 | 0.5% | 0.2% |
| clean | 433 / 1696 | tpr@0.05 | 95.2% | 94.7% |
| clean | 433 / 1696 | fpr@0.05 | 4.8% | 4.6% |
| homoglyph | 433 / 1780 | auroc | 0.991 | 0.989 |
| homoglyph | 433 / 1780 | tpr@0.01 | 88.8% | 88.3% |
| homoglyph | 433 / 1780 | fpr@0.01 | 0.5% | 0.2% |
| homoglyph | 433 / 1780 | tpr@0.05 | 95.7% | 95.0% |
| homoglyph | 433 / 1780 | fpr@0.05 | 4.8% | 4.6% |
| insert_paragraphs | 433 / 1698 | auroc | 0.991 | 0.988 |
| insert_paragraphs | 433 / 1698 | tpr@0.01 | 88.6% | 86.8% |
| insert_paragraphs | 433 / 1698 | fpr@0.01 | 0.5% | 0.2% |
| insert_paragraphs | 433 / 1698 | tpr@0.05 | 94.8% | 94.5% |
| insert_paragraphs | 433 / 1698 | fpr@0.05 | 4.8% | 4.6% |
| number | 433 / 1673 | auroc | 0.989 | 0.985 |
| number | 433 / 1673 | tpr@0.01 | 87.7% | 86.7% |
| number | 433 / 1673 | fpr@0.01 | 0.5% | 0.2% |
| number | 433 / 1673 | tpr@0.05 | 94.6% | 93.7% |
| number | 433 / 1673 | fpr@0.05 | 4.8% | 4.6% |
| paraphrased | 433 / 1748 | auroc | 0.977 | 0.972 |
| paraphrased | 433 / 1748 | tpr@0.01 | 75.2% | 73.3% |
| paraphrased | 433 / 1748 | fpr@0.01 | 0.5% | 0.2% |
| paraphrased | 433 / 1748 | tpr@0.05 | 88.4% | 86.8% |
| paraphrased | 433 / 1748 | fpr@0.05 | 4.8% | 4.6% |
| perplexity_misspelling | 433 / 1725 | auroc | 0.986 | 0.984 |
| perplexity_misspelling | 433 / 1725 | tpr@0.01 | 85.9% | 85.1% |
| perplexity_misspelling | 433 / 1725 | fpr@0.01 | 0.5% | 0.2% |
| perplexity_misspelling | 433 / 1725 | tpr@0.05 | 92.8% | 92.7% |
| perplexity_misspelling | 433 / 1725 | fpr@0.05 | 4.8% | 4.6% |
| synonym | 433 / 1769 | auroc | 0.975 | 0.967 |
| synonym | 433 / 1769 | tpr@0.01 | 75.1% | 75.4% |
| synonym | 433 / 1769 | fpr@0.01 | 0.5% | 0.2% |
| synonym | 433 / 1769 | tpr@0.05 | 88.2% | 86.5% |
| synonym | 433 / 1769 | fpr@0.05 | 4.8% | 4.6% |
| upper_lower | 433 / 1749 | auroc | 0.980 | 0.983 |
| upper_lower | 433 / 1749 | tpr@0.01 | 82.1% | 85.0% |
| upper_lower | 433 / 1749 | fpr@0.01 | 0.5% | 0.2% |
| upper_lower | 433 / 1749 | tpr@0.05 | 90.7% | 92.5% |
| upper_lower | 433 / 1749 | fpr@0.05 | 4.8% | 4.6% |
| whitespace | 433 / 1797 | auroc | 0.991 | 0.988 |
| whitespace | 433 / 1797 | tpr@0.01 | 88.3% | 86.6% |
| whitespace | 433 / 1797 | fpr@0.01 | 0.5% | 0.2% |
| whitespace | 433 / 1797 | tpr@0.05 | 95.3% | 93.4% |
| whitespace | 433 / 1797 | fpr@0.05 | 4.8% | 4.6% |
| zero_width_space | 433 / 1657 | auroc | 0.991 | 0.990 |
| zero_width_space | 433 / 1657 | tpr@0.01 | 88.6% | 86.9% |
| zero_width_space | 433 / 1657 | fpr@0.01 | 0.5% | 0.2% |
| zero_width_space | 433 / 1657 | tpr@0.05 | 94.8% | 94.7% |
| zero_width_space | 433 / 1657 | fpr@0.05 | 4.8% | 4.6% |

## raid_slice:abstracts: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| chatgpt | 433 / 1208 | auroc | 0.999 | 0.999 |
| chatgpt | 433 / 1208 | tpr@0.01 | 96.9% | 97.8% |
| chatgpt | 433 / 1208 | fpr@0.01 | 0.5% | 0.2% |
| chatgpt | 433 / 1208 | tpr@0.05 | 99.3% | 99.7% |
| chatgpt | 433 / 1208 | fpr@0.05 | 4.8% | 4.6% |
| cohere | 433 / 1166 | auroc | 0.942 | 0.942 |
| cohere | 433 / 1166 | tpr@0.01 | 45.5% | 46.7% |
| cohere | 433 / 1166 | fpr@0.01 | 0.5% | 0.2% |
| cohere | 433 / 1166 | tpr@0.05 | 71.5% | 72.5% |
| cohere | 433 / 1166 | fpr@0.05 | 4.8% | 4.6% |
| cohere-chat | 433 / 1216 | auroc | 0.985 | 0.984 |
| cohere-chat | 433 / 1216 | tpr@0.01 | 83.8% | 83.6% |
| cohere-chat | 433 / 1216 | fpr@0.01 | 0.5% | 0.2% |
| cohere-chat | 433 / 1216 | tpr@0.05 | 92.4% | 92.0% |
| cohere-chat | 433 / 1216 | fpr@0.05 | 4.8% | 4.6% |
| gpt2 | 433 / 2453 | auroc | 0.986 | 0.977 |
| gpt2 | 433 / 2453 | tpr@0.01 | 82.0% | 79.4% |
| gpt2 | 433 / 2453 | fpr@0.01 | 0.5% | 0.2% |
| gpt2 | 433 / 2453 | tpr@0.05 | 92.0% | 89.0% |
| gpt2 | 433 / 2453 | fpr@0.05 | 4.8% | 4.6% |
| gpt3 | 433 / 1231 | auroc | 0.993 | 0.994 |
| gpt3 | 433 / 1231 | tpr@0.01 | 84.8% | 85.9% |
| gpt3 | 433 / 1231 | fpr@0.01 | 0.5% | 0.2% |
| gpt3 | 433 / 1231 | tpr@0.05 | 96.9% | 97.1% |
| gpt3 | 433 / 1231 | fpr@0.05 | 4.8% | 4.6% |
| gpt4 | 433 / 1194 | auroc | 0.975 | 0.975 |
| gpt4 | 433 / 1194 | tpr@0.01 | 75.6% | 75.0% |
| gpt4 | 433 / 1194 | fpr@0.01 | 0.5% | 0.2% |
| gpt4 | 433 / 1194 | tpr@0.05 | 87.7% | 88.2% |
| gpt4 | 433 / 1194 | fpr@0.05 | 4.8% | 4.6% |
| llama-chat | 433 / 2421 | auroc | 0.999 | 0.999 |
| llama-chat | 433 / 2421 | tpr@0.01 | 98.1% | 98.4% |
| llama-chat | 433 / 2421 | fpr@0.01 | 0.5% | 0.2% |
| llama-chat | 433 / 2421 | tpr@0.05 | 99.4% | 99.6% |
| llama-chat | 433 / 2421 | fpr@0.05 | 4.8% | 4.6% |
| mistral | 433 / 2509 | auroc | 0.967 | 0.958 |
| mistral | 433 / 2509 | tpr@0.01 | 74.7% | 73.3% |
| mistral | 433 / 2509 | fpr@0.01 | 0.5% | 0.2% |
| mistral | 433 / 2509 | tpr@0.05 | 85.3% | 84.4% |
| mistral | 433 / 2509 | fpr@0.05 | 4.8% | 4.6% |
| mistral-chat | 433 / 2454 | auroc | 0.997 | 0.997 |
| mistral-chat | 433 / 2454 | tpr@0.01 | 94.8% | 95.2% |
| mistral-chat | 433 / 2454 | fpr@0.01 | 0.5% | 0.2% |
| mistral-chat | 433 / 2454 | tpr@0.05 | 98.8% | 98.5% |
| mistral-chat | 433 / 2454 | fpr@0.05 | 4.8% | 4.6% |
| mpt | 433 / 2468 | auroc | 0.978 | 0.973 |
| mpt | 433 / 2468 | tpr@0.01 | 79.7% | 77.0% |
| mpt | 433 / 2468 | fpr@0.01 | 0.5% | 0.2% |
| mpt | 433 / 2468 | tpr@0.05 | 89.3% | 87.7% |
| mpt | 433 / 2468 | fpr@0.05 | 4.8% | 4.6% |
| mpt-chat | 433 / 2374 | auroc | 0.998 | 0.997 |
| mpt-chat | 433 / 2374 | tpr@0.01 | 96.5% | 95.8% |
| mpt-chat | 433 / 2374 | fpr@0.01 | 0.5% | 0.2% |
| mpt-chat | 433 / 2374 | tpr@0.05 | 99.3% | 98.8% |
| mpt-chat | 433 / 2374 | fpr@0.05 | 4.8% | 4.6% |

## raid_slice:abstracts: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 7 / 4515 | auroc | 0.991 | 0.976 |
| 0-100 | 7 / 4515 | tpr@0.01 | 84.9% | 83.8% |
| 0-100 | 7 / 4515 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 7 / 4515 | tpr@0.05 | 94.0% | 93.4% |
| 0-100 | 7 / 4515 | fpr@0.05 | 0.0% | 0.0% |
| 101-200 | 342 / 9479 | auroc | 0.984 | 0.983 |
| 101-200 | 342 / 9479 | tpr@0.01 | 85.1% | 85.7% |
| 101-200 | 342 / 9479 | fpr@0.01 | 0.3% | 0.3% |
| 101-200 | 342 / 9479 | tpr@0.05 | 92.9% | 93.0% |
| 101-200 | 342 / 9479 | fpr@0.05 | 5.6% | 5.6% |
| >200 | 84 / 6700 | auroc | 0.986 | 0.982 |
| >200 | 84 / 6700 | tpr@0.01 | 83.8% | 81.7% |
| >200 | 84 / 6700 | fpr@0.01 | 1.2% | 0.0% |
| >200 | 84 / 6700 | tpr@0.05 | 91.6% | 89.8% |
| >200 | 84 / 6700 | fpr@0.05 | 2.4% | 1.2% |

## detectrl:arxiv: humans_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| human, LLM-polished | 323 / 0 | fpr@0.01 | 6.2% | 5.6% |
| human, LLM-polished | 323 / 0 | fpr@0.05 | 25.4% | 17.3% |
| human, back-translated | 335 / 0 | fpr@0.01 | 0.0% | 0.0% |
| human, back-translated | 335 / 0 | fpr@0.05 | 0.0% | 0.6% |
| human, paraphrased (DIPPER) | 251 / 0 | fpr@0.01 | 0.8% | 0.4% |
| human, paraphrased (DIPPER) | 251 / 0 | fpr@0.05 | 15.5% | 11.2% |
| human, perturbed | 993 / 0 | fpr@0.01 | 0.0% | 0.0% |
| human, perturbed | 993 / 0 | fpr@0.05 | 0.0% | 0.0% |
| paraphrase_dipper_llm | 17 / 0 | fpr@0.01 | 76.5% | 70.6% |
| paraphrase_dipper_llm | 17 / 0 | fpr@0.05 | 94.1% | 88.2% |

## detectrl:arxiv: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| LLM-polished | 7296 / 564 | auroc | 0.984 | 0.976 |
| LLM-polished | 7296 / 564 | tpr@0.01 | 77.8% | 75.5% |
| LLM-polished | 7296 / 564 | fpr@0.01 | 0.0% | 0.1% |
| LLM-polished | 7296 / 564 | tpr@0.05 | 90.1% | 88.8% |
| LLM-polished | 7296 / 564 | fpr@0.05 | 0.7% | 1.7% |
| back-translated | 7296 / 563 | auroc | 0.754 | 0.737 |
| back-translated | 7296 / 563 | tpr@0.01 | 10.3% | 11.2% |
| back-translated | 7296 / 563 | fpr@0.01 | 0.0% | 0.1% |
| back-translated | 7296 / 563 | tpr@0.05 | 26.5% | 32.1% |
| back-translated | 7296 / 563 | fpr@0.05 | 0.7% | 1.7% |
| character / word perturbation | 7296 / 1663 | auroc | 0.927 | 0.950 |
| character / word perturbation | 7296 / 1663 | tpr@0.01 | 40.2% | 58.5% |
| character / word perturbation | 7296 / 1663 | fpr@0.01 | 0.0% | 0.1% |
| character / word perturbation | 7296 / 1663 | tpr@0.05 | 65.5% | 75.9% |
| character / word perturbation | 7296 / 1663 | fpr@0.05 | 0.7% | 1.7% |
| clean | 7296 / 1985 | auroc | 0.994 | 0.990 |
| clean | 7296 / 1985 | tpr@0.01 | 81.9% | 80.1% |
| clean | 7296 / 1985 | fpr@0.01 | 0.0% | 0.1% |
| clean | 7296 / 1985 | tpr@0.05 | 92.5% | 90.9% |
| clean | 7296 / 1985 | fpr@0.05 | 0.7% | 1.7% |
| paraphrased (DIPPER) | 7296 / 556 | auroc | 0.993 | 0.986 |
| paraphrased (DIPPER) | 7296 / 556 | tpr@0.01 | 78.1% | 74.8% |
| paraphrased (DIPPER) | 7296 / 556 | fpr@0.01 | 0.0% | 0.1% |
| paraphrased (DIPPER) | 7296 / 556 | tpr@0.05 | 89.2% | 87.1% |
| paraphrased (DIPPER) | 7296 / 556 | fpr@0.05 | 0.7% | 1.7% |
| prompt attack | 7296 / 1201 | auroc | 0.980 | 0.970 |
| prompt attack | 7296 / 1201 | tpr@0.01 | 67.7% | 67.7% |
| prompt attack | 7296 / 1201 | fpr@0.01 | 0.0% | 0.1% |
| prompt attack | 7296 / 1201 | tpr@0.05 | 81.7% | 79.7% |
| prompt attack | 7296 / 1201 | fpr@0.05 | 0.7% | 1.7% |

## detectrl:arxiv: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| ChatGPT | 7296 / 1628 | auroc | 0.971 | 0.977 |
| ChatGPT | 7296 / 1628 | tpr@0.01 | 74.5% | 84.2% |
| ChatGPT | 7296 / 1628 | fpr@0.01 | 0.0% | 0.1% |
| ChatGPT | 7296 / 1628 | tpr@0.05 | 86.2% | 91.0% |
| ChatGPT | 7296 / 1628 | fpr@0.05 | 0.7% | 1.7% |
| Claude-instant | 7296 / 1632 | auroc | 0.876 | 0.876 |
| Claude-instant | 7296 / 1632 | tpr@0.01 | 26.7% | 23.7% |
| Claude-instant | 7296 / 1632 | fpr@0.01 | 0.0% | 0.1% |
| Claude-instant | 7296 / 1632 | tpr@0.05 | 48.5% | 49.4% |
| Claude-instant | 7296 / 1632 | fpr@0.05 | 0.7% | 1.7% |
| Google-PaLM | 7296 / 1648 | auroc | 0.975 | 0.968 |
| Google-PaLM | 7296 / 1648 | tpr@0.01 | 65.3% | 67.4% |
| Google-PaLM | 7296 / 1648 | fpr@0.01 | 0.0% | 0.1% |
| Google-PaLM | 7296 / 1648 | tpr@0.05 | 82.6% | 83.4% |
| Google-PaLM | 7296 / 1648 | fpr@0.05 | 0.7% | 1.7% |
| Llama-2-70b | 7296 / 1603 | auroc | 0.990 | 0.991 |
| Llama-2-70b | 7296 / 1603 | tpr@0.01 | 81.3% | 87.6% |
| Llama-2-70b | 7296 / 1603 | fpr@0.01 | 0.0% | 0.1% |
| Llama-2-70b | 7296 / 1603 | tpr@0.05 | 92.9% | 94.4% |
| Llama-2-70b | 7296 / 1603 | fpr@0.05 | 0.7% | 1.7% |

## detectrl:arxiv: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 177 / 856 | auroc | 0.930 | 0.902 |
| 0-100 | 177 / 856 | tpr@0.01 | 66.0% | 62.7% |
| 0-100 | 177 / 856 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 177 / 856 | tpr@0.05 | 83.3% | 79.0% |
| 0-100 | 177 / 856 | fpr@0.05 | 6.8% | 10.2% |
| 101-200 | 5303 / 4426 | auroc | 0.948 | 0.948 |
| 101-200 | 5303 / 4426 | tpr@0.01 | 59.7% | 63.4% |
| 101-200 | 5303 / 4426 | fpr@0.01 | 0.0% | 0.1% |
| 101-200 | 5303 / 4426 | tpr@0.05 | 76.4% | 78.7% |
| 101-200 | 5303 / 4426 | fpr@0.05 | 0.7% | 1.9% |
| >200 | 1816 / 1250 | auroc | 0.956 | 0.964 |
| >200 | 1816 / 1250 | tpr@0.01 | 66.2% | 75.0% |
| >200 | 1816 / 1250 | fpr@0.01 | 0.0% | 0.0% |
| >200 | 1816 / 1250 | tpr@0.05 | 77.3% | 82.3% |
| >200 | 1816 / 1250 | fpr@0.05 | 0.1% | 0.2% |

## mage:sci_gen: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| clean | 2373 / 2183 | auroc | 0.992 | 0.995 |
| clean | 2373 / 2183 | tpr@0.01 | 79.0% | 84.7% |
| clean | 2373 / 2183 | fpr@0.01 | 0.5% | 0.6% |
| clean | 2373 / 2183 | tpr@0.05 | 94.2% | 96.9% |
| clean | 2373 / 2183 | fpr@0.05 | 3.9% | 4.2% |

## mage:sci_gen: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 13B | 2373 / 80 | auroc | 0.992 | 0.990 |
| 13B | 2373 / 80 | tpr@0.01 | 77.5% | 81.2% |
| 13B | 2373 / 80 | fpr@0.01 | 0.5% | 0.6% |
| 13B | 2373 / 80 | tpr@0.05 | 90.0% | 92.5% |
| 13B | 2373 / 80 | fpr@0.05 | 3.9% | 4.2% |
| 30B | 2373 / 91 | auroc | 0.982 | 0.985 |
| 30B | 2373 / 91 | tpr@0.01 | 64.8% | 71.4% |
| 30B | 2373 / 91 | fpr@0.01 | 0.5% | 0.6% |
| 30B | 2373 / 91 | tpr@0.05 | 89.0% | 93.4% |
| 30B | 2373 / 91 | fpr@0.05 | 3.9% | 4.2% |
| 65B | 2373 / 92 | auroc | 0.988 | 0.990 |
| 65B | 2373 / 92 | tpr@0.01 | 69.6% | 75.0% |
| 65B | 2373 / 92 | fpr@0.01 | 0.5% | 0.6% |
| 65B | 2373 / 92 | tpr@0.05 | 88.0% | 92.4% |
| 65B | 2373 / 92 | fpr@0.05 | 3.9% | 4.2% |
| 7B | 2373 / 88 | auroc | 0.993 | 0.995 |
| 7B | 2373 / 88 | tpr@0.01 | 79.5% | 84.1% |
| 7B | 2373 / 88 | fpr@0.01 | 0.5% | 0.6% |
| 7B | 2373 / 88 | tpr@0.05 | 95.5% | 97.7% |
| 7B | 2373 / 88 | fpr@0.05 | 3.9% | 4.2% |
| GLM130B | 2373 / 75 | auroc | 0.994 | 0.992 |
| GLM130B | 2373 / 75 | tpr@0.01 | 77.3% | 84.0% |
| GLM130B | 2373 / 75 | fpr@0.01 | 0.5% | 0.6% |
| GLM130B | 2373 / 75 | tpr@0.05 | 96.0% | 96.0% |
| GLM130B | 2373 / 75 | fpr@0.05 | 3.9% | 4.2% |
| bloom_7b | 2373 / 64 | auroc | 0.999 | 1.000 |
| bloom_7b | 2373 / 64 | tpr@0.01 | 96.9% | 100.0% |
| bloom_7b | 2373 / 64 | fpr@0.01 | 0.5% | 0.6% |
| bloom_7b | 2373 / 64 | tpr@0.05 | 100.0% | 100.0% |
| bloom_7b | 2373 / 64 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_base | 2373 / 87 | auroc | 0.989 | 0.993 |
| flan_t5_base | 2373 / 87 | tpr@0.01 | 64.4% | 74.7% |
| flan_t5_base | 2373 / 87 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_base | 2373 / 87 | tpr@0.05 | 93.1% | 96.6% |
| flan_t5_base | 2373 / 87 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_large | 2373 / 88 | auroc | 0.987 | 0.990 |
| flan_t5_large | 2373 / 88 | tpr@0.01 | 58.0% | 61.4% |
| flan_t5_large | 2373 / 88 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_large | 2373 / 88 | tpr@0.05 | 88.6% | 96.6% |
| flan_t5_large | 2373 / 88 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_small | 2373 / 87 | auroc | 0.985 | 0.991 |
| flan_t5_small | 2373 / 87 | tpr@0.01 | 54.0% | 71.3% |
| flan_t5_small | 2373 / 87 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_small | 2373 / 87 | tpr@0.05 | 87.4% | 93.1% |
| flan_t5_small | 2373 / 87 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_xl | 2373 / 80 | auroc | 0.977 | 0.986 |
| flan_t5_xl | 2373 / 80 | tpr@0.01 | 50.0% | 62.5% |
| flan_t5_xl | 2373 / 80 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_xl | 2373 / 80 | tpr@0.05 | 82.5% | 92.5% |
| flan_t5_xl | 2373 / 80 | fpr@0.05 | 3.9% | 4.2% |
| flan_t5_xxl | 2373 / 90 | auroc | 0.996 | 0.998 |
| flan_t5_xxl | 2373 / 90 | tpr@0.01 | 80.0% | 91.1% |
| flan_t5_xxl | 2373 / 90 | fpr@0.01 | 0.5% | 0.6% |
| flan_t5_xxl | 2373 / 90 | tpr@0.05 | 96.7% | 100.0% |
| flan_t5_xxl | 2373 / 90 | fpr@0.05 | 3.9% | 4.2% |
| gpt-3.5-trubo | 2373 / 94 | auroc | 0.999 | 0.998 |
| gpt-3.5-trubo | 2373 / 94 | tpr@0.01 | 94.7% | 95.7% |
| gpt-3.5-trubo | 2373 / 94 | fpr@0.01 | 0.5% | 0.6% |
| gpt-3.5-trubo | 2373 / 94 | tpr@0.05 | 98.9% | 98.9% |
| gpt-3.5-trubo | 2373 / 94 | fpr@0.05 | 3.9% | 4.2% |
| gpt_j | 2373 / 54 | auroc | 0.999 | 1.000 |
| gpt_j | 2373 / 54 | tpr@0.01 | 94.4% | 98.1% |
| gpt_j | 2373 / 54 | fpr@0.01 | 0.5% | 0.6% |
| gpt_j | 2373 / 54 | tpr@0.05 | 100.0% | 100.0% |
| gpt_j | 2373 / 54 | fpr@0.05 | 3.9% | 4.2% |
| gpt_neox | 2373 / 36 | auroc | 0.999 | 0.999 |
| gpt_neox | 2373 / 36 | tpr@0.01 | 88.9% | 94.4% |
| gpt_neox | 2373 / 36 | fpr@0.01 | 0.5% | 0.6% |
| gpt_neox | 2373 / 36 | tpr@0.05 | 100.0% | 100.0% |
| gpt_neox | 2373 / 36 | fpr@0.05 | 3.9% | 4.2% |
| opt_1.3b | 2373 / 84 | auroc | 0.995 | 0.995 |
| opt_1.3b | 2373 / 84 | tpr@0.01 | 89.3% | 92.9% |
| opt_1.3b | 2373 / 84 | fpr@0.01 | 0.5% | 0.6% |
| opt_1.3b | 2373 / 84 | tpr@0.05 | 96.4% | 97.6% |
| opt_1.3b | 2373 / 84 | fpr@0.05 | 3.9% | 4.2% |
| opt_125m | 2373 / 77 | auroc | 0.973 | 0.991 |
| opt_125m | 2373 / 77 | tpr@0.01 | 67.5% | 75.3% |
| opt_125m | 2373 / 77 | fpr@0.01 | 0.5% | 0.6% |
| opt_125m | 2373 / 77 | tpr@0.05 | 84.4% | 93.5% |
| opt_125m | 2373 / 77 | fpr@0.05 | 3.9% | 4.2% |
| opt_13b | 2373 / 74 | auroc | 0.999 | 0.999 |
| opt_13b | 2373 / 74 | tpr@0.01 | 94.6% | 95.9% |
| opt_13b | 2373 / 74 | fpr@0.01 | 0.5% | 0.6% |
| opt_13b | 2373 / 74 | tpr@0.05 | 98.6% | 98.6% |
| opt_13b | 2373 / 74 | fpr@0.05 | 3.9% | 4.2% |
| opt_2.7b | 2373 / 85 | auroc | 0.999 | 0.999 |
| opt_2.7b | 2373 / 85 | tpr@0.01 | 96.5% | 96.5% |
| opt_2.7b | 2373 / 85 | fpr@0.01 | 0.5% | 0.6% |
| opt_2.7b | 2373 / 85 | tpr@0.05 | 98.8% | 98.8% |
| opt_2.7b | 2373 / 85 | fpr@0.05 | 3.9% | 4.2% |
| opt_30b | 2373 / 85 | auroc | 1.000 | 1.000 |
| opt_30b | 2373 / 85 | tpr@0.01 | 98.8% | 98.8% |
| opt_30b | 2373 / 85 | fpr@0.01 | 0.5% | 0.6% |
| opt_30b | 2373 / 85 | tpr@0.05 | 100.0% | 100.0% |
| opt_30b | 2373 / 85 | fpr@0.05 | 3.9% | 4.2% |
| opt_350m | 2373 / 82 | auroc | 0.998 | 0.999 |
| opt_350m | 2373 / 82 | tpr@0.01 | 90.2% | 95.1% |
| opt_350m | 2373 / 82 | fpr@0.01 | 0.5% | 0.6% |
| opt_350m | 2373 / 82 | tpr@0.05 | 98.8% | 100.0% |
| opt_350m | 2373 / 82 | fpr@0.05 | 3.9% | 4.2% |
| opt_6.7b | 2373 / 84 | auroc | 0.995 | 0.997 |
| opt_6.7b | 2373 / 84 | tpr@0.01 | 83.3% | 91.7% |
| opt_6.7b | 2373 / 84 | fpr@0.01 | 0.5% | 0.6% |
| opt_6.7b | 2373 / 84 | tpr@0.05 | 96.4% | 97.6% |
| opt_6.7b | 2373 / 84 | fpr@0.05 | 3.9% | 4.2% |
| opt_iml_30b | 2373 / 86 | auroc | 0.996 | 0.997 |
| opt_iml_30b | 2373 / 86 | tpr@0.01 | 88.4% | 87.2% |
| opt_iml_30b | 2373 / 86 | fpr@0.01 | 0.5% | 0.6% |
| opt_iml_30b | 2373 / 86 | tpr@0.05 | 96.5% | 97.7% |
| opt_iml_30b | 2373 / 86 | fpr@0.05 | 3.9% | 4.2% |
| opt_iml_max_1.3b | 2373 / 92 | auroc | 0.992 | 0.993 |
| opt_iml_max_1.3b | 2373 / 92 | tpr@0.01 | 80.4% | 87.0% |
| opt_iml_max_1.3b | 2373 / 92 | fpr@0.01 | 0.5% | 0.6% |
| opt_iml_max_1.3b | 2373 / 92 | tpr@0.05 | 90.2% | 95.7% |
| opt_iml_max_1.3b | 2373 / 92 | fpr@0.05 | 3.9% | 4.2% |
| t0_11b | 2373 / 89 | auroc | 0.993 | 0.994 |
| t0_11b | 2373 / 89 | tpr@0.01 | 71.9% | 78.7% |
| t0_11b | 2373 / 89 | fpr@0.01 | 0.5% | 0.6% |
| t0_11b | 2373 / 89 | tpr@0.05 | 95.5% | 95.5% |
| t0_11b | 2373 / 89 | fpr@0.05 | 3.9% | 4.2% |
| t0_3b | 2373 / 90 | auroc | 0.993 | 0.995 |
| t0_3b | 2373 / 90 | tpr@0.01 | 71.1% | 78.9% |
| t0_3b | 2373 / 90 | fpr@0.01 | 0.5% | 0.6% |
| t0_3b | 2373 / 90 | tpr@0.05 | 95.6% | 97.8% |
| t0_3b | 2373 / 90 | fpr@0.05 | 3.9% | 4.2% |
| text-davinci-002 | 2373 / 58 | auroc | 0.989 | 0.995 |
| text-davinci-002 | 2373 / 58 | tpr@0.01 | 69.0% | 81.0% |
| text-davinci-002 | 2373 / 58 | fpr@0.01 | 0.5% | 0.6% |
| text-davinci-002 | 2373 / 58 | tpr@0.05 | 93.1% | 98.3% |
| text-davinci-002 | 2373 / 58 | fpr@0.05 | 3.9% | 4.2% |
| text-davinci-003 | 2373 / 91 | auroc | 0.999 | 1.000 |
| text-davinci-003 | 2373 / 91 | tpr@0.01 | 95.6% | 97.8% |
| text-davinci-003 | 2373 / 91 | fpr@0.01 | 0.5% | 0.6% |
| text-davinci-003 | 2373 / 91 | tpr@0.05 | 100.0% | 100.0% |
| text-davinci-003 | 2373 / 91 | fpr@0.05 | 3.9% | 4.2% |

## mage:sci_gen: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 291 / 745 | auroc | 0.962 | 0.973 |
| 0-100 | 291 / 745 | tpr@0.01 | 61.7% | 71.0% |
| 0-100 | 291 / 745 | fpr@0.01 | 1.7% | 1.4% |
| 0-100 | 291 / 745 | tpr@0.05 | 90.1% | 93.7% |
| 0-100 | 291 / 745 | fpr@0.05 | 12.7% | 13.7% |
| 101-200 | 1566 / 606 | auroc | 0.995 | 0.995 |
| 101-200 | 1566 / 606 | tpr@0.01 | 83.8% | 88.1% |
| 101-200 | 1566 / 606 | fpr@0.01 | 0.4% | 0.6% |
| 101-200 | 1566 / 606 | tpr@0.05 | 95.4% | 97.9% |
| 101-200 | 1566 / 606 | fpr@0.05 | 3.2% | 3.6% |
| >200 | 516 / 832 | auroc | 0.998 | 1.000 |
| >200 | 516 / 832 | tpr@0.01 | 91.0% | 94.6% |
| >200 | 516 / 832 | fpr@0.01 | 0.0% | 0.2% |
| >200 | 516 / 832 | tpr@0.05 | 97.1% | 99.2% |
| >200 | 516 / 832 | fpr@0.05 | 1.0% | 0.8% |

## mage:pubmed: ai_by_attack

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| clean | 200 / 200 | auroc | 0.980 | 0.995 |
| clean | 200 / 200 | tpr@0.01 | 75.5% | 80.0% |
| clean | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| clean | 200 / 200 | tpr@0.05 | 89.5% | 93.5% |
| clean | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| paraphrased (GPT-3.5) | 200 / 400 | auroc | 0.667 | 0.710 |
| paraphrased (GPT-3.5) | 200 / 400 | tpr@0.01 | 10.0% | 9.5% |
| paraphrased (GPT-3.5) | 200 / 400 | fpr@0.01 | 0.0% | 0.0% |
| paraphrased (GPT-3.5) | 200 / 400 | tpr@0.05 | 20.5% | 20.0% |
| paraphrased (GPT-3.5) | 200 / 400 | fpr@0.05 | 6.0% | 2.5% |

## mage:pubmed: ai_by_generator

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| gpt4 | 200 / 200 | auroc | 0.980 | 0.995 |
| gpt4 | 200 / 200 | tpr@0.01 | 75.5% | 80.0% |
| gpt4 | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| gpt4 | 200 / 200 | tpr@0.05 | 89.5% | 93.5% |
| gpt4 | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| gpt4_para | 200 / 200 | auroc | 0.807 | 0.865 |
| gpt4_para | 200 / 200 | tpr@0.01 | 18.5% | 17.5% |
| gpt4_para | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| gpt4_para | 200 / 200 | tpr@0.05 | 35.5% | 36.5% |
| gpt4_para | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |
| human_para | 200 / 200 | auroc | 0.526 | 0.554 |
| human_para | 200 / 200 | tpr@0.01 | 1.5% | 1.5% |
| human_para | 200 / 200 | fpr@0.01 | 0.0% | 0.0% |
| human_para | 200 / 200 | tpr@0.05 | 5.5% | 3.5% |
| human_para | 200 / 200 | fpr@0.05 | 6.0% | 2.5% |

## mage:pubmed: by_length

| set | humans / AI | metric | LIVE | NEW |
|---|---|---|---|---|
| 0-100 | 3 / 74 | auroc | 1.000 | 1.000 |
| 0-100 | 3 / 74 | tpr@0.01 | 52.7% | 44.6% |
| 0-100 | 3 / 74 | fpr@0.01 | 0.0% | 0.0% |
| 0-100 | 3 / 74 | tpr@0.05 | 70.3% | 68.9% |
| 0-100 | 3 / 74 | fpr@0.05 | 0.0% | 0.0% |
| 101-200 | 197 / 361 | auroc | 0.703 | 0.734 |
| 101-200 | 197 / 361 | tpr@0.01 | 24.7% | 26.9% |
| 101-200 | 197 / 361 | fpr@0.01 | 0.0% | 0.0% |
| 101-200 | 197 / 361 | tpr@0.05 | 34.1% | 34.9% |
| 101-200 | 197 / 361 | fpr@0.05 | 6.1% | 2.5% |
| >200 | 0 / 165 | tpr@0.01 | 38.2% | 41.2% |
| >200 | 0 / 165 | tpr@0.05 | 52.1% | 54.5% |

