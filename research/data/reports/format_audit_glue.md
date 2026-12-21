# Glued text: found after the rules of section 15.1 (docs section 15.2)

Model view (after our normaliser). % of texts with at least one match; AUROC of the rate per 1,000 characters with AI as positive (below 0.5 = marks human text).

| set | class | n | no space after a full stop % | glued word of 20+ letters % |
|---|---|---|---|---|
| train_live | ai | 11525 | 0.3 | 1.0 |
| train_live | human | 7629 | 16.4 | 3.1 |
| train_p14 | ai | 14585 | 0.3 | 1.3 |
| train_p14 | human | 10294 | 12.3 | 3.2 |
| raid | ai | 796 | 0.1 | 2.1 |
| raid | ai_edited | 9596 | 0.3 | 1.3 |
| raid | human | 113 | 0.0 | 0.0 |
| raid | human_edited | 1552 | 1.1 | 0.8 |
| detectrl | ai | 233 | 15.9 | 2.1 |
| detectrl | ai_edited | 1545 | 2.9 | 1.1 |
| detectrl | ai_polished | 217 | 23.5 | 0.9 |
| detectrl | human | 1247 | 27.0 | 44.3 |
| detectrl | human_edited | 649 | 13.1 | 34.1 |
| detectrl | human_polished | 125 | 16.0 | 0.8 |
| choosing | ai | 3000 | 12.5 | 1.0 |
| choosing | ai_edited | 5000 | 0.1 | 0.8 |
| choosing | ai_polished | 1000 | 18.7 | 0.6 |
| choosing | human | 1000 | 26.6 | 44.8 |
| choosing | human_edited | 5000 | 15.9 | 30.5 |
| choosing | human_polished | 1000 | 13.1 | 0.8 |

| set | AUROC, no space after a full stop | AUROC, glued word of 20+ letters |
|---|---|---|
| train_live | 0.420 | 0.490 |
| train_p14 | 0.439 | 0.491 |
| raid | 0.496 | 0.503 |
| detectrl | 0.428 | 0.314 |
| choosing | 0.449 | 0.363 |

## Our training sources, by source

| set | source | label | n | no space after a full stop % |
|---|---|---|---|---|
| train_live | informal | AI | 181 | 0.0 |
| train_live | localgen | AI | 1916 | 0.0 |
| train_live | mage | human | 1418 | 0.4 |
| train_live | mage | AI | 4036 | 0.6 |
| train_live | pes2o | human | 4641 | 22.0 |
| train_live | raid | human | 481 | 1.0 |
| train_live | raid | AI | 5392 | 0.2 |
| train_live | thesis | human | 1089 | 19.7 |
| train_p14 | informal | AI | 181 | 0.0 |
| train_p14 | localgen | AI | 1916 | 0.0 |
| train_p14 | mage | human | 1418 | 0.4 |
| train_p14 | mage | AI | 4036 | 0.6 |
| train_p14 | pes2o | human | 4641 | 22.0 |
| train_p14 | raid | human | 481 | 1.0 |
| train_p14 | raid | AI | 5392 | 0.2 |
| train_p14 | step2 | human | 2665 | 0.8 |
| train_p14 | step2 | AI | 3060 | 0.0 |
| train_p14 | thesis | human | 1089 | 19.7 |

## In the source documents (before windows)

- pes2o: 25.1 % of 4000 documents
- theses_fr: 16.5 % of 3000 documents
