# Threshold options for 2026.12.3 (ModernBERT-only fusion)

Thresholds come from our calibration humans only; the held-out new-genre humans and the benchmarks (independent view, per-text mean score) only evaluate them. Each cell is 1 % point / 5 % point. Benchmark cells: TPR, then clean-human FPR.

| rule | thresholds 1 % / 5 % | held-out new genres: human FPR | of which webtext | of which SEO | detectrl | mage | raid_slice |
|---|---|---|---|---|---|---|---|
| A: stricter of 4 pools (staged 2026.12.3) | 0.9872 / 0.9841 | 0.8% / 4.8% | 1.9% / 17.9% | 3.0% / 9.1% | TPR 26.2% / 52.4%; FPR 0.0% / 0.1% | TPR 30.7% / 61.1%; FPR 0.1% / 1.0% | TPR 46.2% / 77.4%; FPR 0.0% / 0.4% |
| B: stricter of 3 pools (2026.12.2 rule, no new genres) | 0.9861 / 0.9178 | 2.7% / 11.6% | 9.8% / 38.6% | 6.6% / 19.2% | TPR 43.9% / 67.5%; FPR 0.0% / 0.7% | TPR 51.6% / 76.8%; FPR 0.4% / 4.7% | TPR 70.2% / 87.0%; FPR 0.2% / 1.6% |
| C: all calibration humans pooled | 0.9868 / 0.9695 | 1.8% / 8.8% | 6.1% / 31.2% | 4.9% / 14.2% | TPR 35.3% / 62.5%; FPR 0.0% / 0.3% | TPR 41.6% / 71.6%; FPR 0.2% / 2.8% | TPR 61.0% / 84.2%; FPR 0.1% / 1.1% |
