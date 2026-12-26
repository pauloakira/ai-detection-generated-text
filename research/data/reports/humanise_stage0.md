# Humanised AI text, stage 0: the gap on our own texts

Rules: docs sections 17.11-17.12 and 17.17. Test-split peS2o papers only; held-out prompts H5 and H6. A is the live model (2026.12.4) as deployed (version 1 windows, its own thresholds); V2 is the closest four-class run (version 2 windows, its calibration with the polished limit); Av2 is A on version 2 windows, for information. Flagged = at each model's own 1 % point. Nothing from the user's paper is used.

**Go / stop: GO.** The live model catches 62.5 % of the unhumanised and 33.3 % of the humanised AI abstracts of the same 48 papers: a gap of 29.2 points (95 % interval 12.5 to 45.8). The rule asks for at least 15 points with the interval above 0.

## Paired gap (unhumanised minus humanised AI, same papers)

| group | n | A unhumanised | A humanised | A gap (95 % interval) | V2 unhumanised | V2 humanised | V2 gap (95 % interval) | Av2 humanised |
|---|---|---|---|---|---|---|---|---|
| all | 48 | 62.5 | 33.3 | 29.2 (12.5 to 45.8) | 79.2 | 62.5 | 16.7 (6.2 to 29.2) | 33.3 |
| writer claude-sonnet-5.6 | 16 | 50.0 | 31.2 | 18.8 (-18.8 to 56.2) | 87.5 | 68.8 | 18.8 (-6.2 to 43.8) | 31.2 |
| writer gpt-5.4 | 16 | 100.0 | 43.8 | 56.2 (31.2 to 75.2) | 100.0 | 87.5 | 12.5 (0.0 to 31.2) | 43.8 |
| writer qwen4-max | 16 | 37.5 | 25.0 | 12.5 (0.0 to 31.2) | 50.0 | 31.2 | 18.8 (0.0 to 37.5) | 25.0 |
| humaniser claude-sonnet-5.6 (seen) | 24 | 62.5 | 25.0 | 37.5 (16.7 to 62.5) | 83.3 | 62.5 | 20.8 (4.2 to 41.7) | 25.0 |
| humaniser gpt-5.4 (seen) | 24 | 62.5 | 41.7 | 20.8 (0.0 to 45.8) | 75.0 | 62.5 | 12.5 (0.0 to 29.2) | 41.7 |
| seen humanisers | 48 | 62.5 | 33.3 | 29.2 (12.5 to 43.8) | 79.2 | 62.5 | 16.7 (4.2 to 29.2) | 33.3 |
| prompt H5 | 24 | 62.5 | 50.0 | 12.5 (-12.5 to 37.5) | 75.0 | 66.7 | 8.3 (-8.3 to 25.0) | 50.0 |
| prompt H6 | 24 | 62.5 | 16.7 | 45.8 (25.0 to 66.7) | 83.3 | 58.3 | 25.0 (8.3 to 45.8) | 16.7 |
| similarity < 0.4 | 12 | 83.3 | 66.7 | 16.7 (-25.0 to 50.0) | 100.0 | 83.3 | 16.7 (0.0 to 41.7) | 66.7 |
| similarity 0.4-0.6 | 20 | 55.0 | 25.0 | 30.0 (5.0 to 55.0) | 65.0 | 45.0 | 20.0 (0.0 to 45.0) | 25.0 |
| similarity 0.6-0.8 | 16 | 56.2 | 18.8 | 37.5 (12.5 to 62.5) | 81.2 | 68.8 | 12.5 (0.0 to 31.2) | 18.8 |

## How much the humanisers changed the text

Similarity to the source (pipeline.academic2.similarity; 1 = unchanged).

| humaniser | humanised AI: median similarity | below 0.4 | humanised human: median similarity | human rewrites dropped below 0.4 |
|---|---|---|---|---|
| claude-sonnet-5.6 | 0.48 | 3 of 24 | 0.44 | 4 of 24 |
| gpt-5.4 | 0.60 | 9 of 24 | 0.43 | 10 of 24 |

## Humanised human text flagged (false flags)

| | A | V2 | Av2 |
|---|---|---|---|
| humanised human, 1 % point (n 34) | 0.0 | 0.0 | 0.0 |
| humanised human, 5 % point | 8.8 | 2.9 | 8.8 |
| the same papers' original abstracts, 1 % point (n 48) | 2.1 | 0.0 | 2.1 |
| humanised human by claude-sonnet-5.6, 1 % point | 0.0 | 0.0 | 0.0 |
| humanised human by gpt-5.4, 1 % point | 0.0 | 0.0 | 0.0 |
