# Formatting audit (docs section 15.1)

Content-free logistic probe, grouped 5-fold cross-validation, AUROC (0.5 = no signal). *model* = text after our shared normaliser, which is what the detector reads; *raw* = text as the source gives it. Benchmarks: academic domains, choosing half only.

## Verdict

- **train_live: watch.** Format-only probe within the training set 0.744; trained there, on the benchmarks: raid 0.568, detectrl 0.530, choosing 0.559
- **train_p14: watch.** Format-only probe within the training set 0.702; trained there, on the benchmarks: raid 0.556, detectrl 0.529, choosing 0.563

## Within each set (cross-validated AUROC)

| set | view | n | format | format + length | length only | + extra | lines | spaces | quotes | dashes | unicode |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train_live | model | 19154 | 0.744 | 0.781 | 0.761 | 0.792 | 0.644 | 0.500 | 0.587 | 0.530 | 0.635 |
| train_p14 | model | 24879 | 0.702 | 0.744 | 0.719 | 0.750 | 0.622 | 0.500 | 0.562 | 0.523 | 0.628 |
| raid | raw | 12057 | 0.923 | 0.922 | 0.574 | 0.922 | 0.916 | 0.641 | 0.515 | 0.526 | 0.492 |
| raid | model | 12057 | 0.630 | 0.631 | 0.569 | 0.677 | 0.570 | 0.500 | 0.515 | 0.530 | 0.539 |
| detectrl | raw | 4016 | 0.629 | 0.635 | 0.577 | 0.727 | 0.570 | 0.495 | 0.522 | 0.521 | 0.529 |
| detectrl | model | 4016 | 0.621 | 0.626 | 0.577 | 0.723 | 0.570 | 0.500 | 0.522 | 0.521 | 0.523 |
| choosing | raw | 16000 | 0.626 | 0.629 | 0.585 | 0.694 | 0.583 | 0.511 | 0.515 | 0.534 | 0.518 |
| choosing | model | 16000 | 0.618 | 0.622 | 0.586 | 0.689 | 0.583 | 0.500 | 0.515 | 0.534 | 0.515 |

## Trained on one set, tested on another (model view unless marked)

| direction | format | format + length | length only | + extra |
|---|---|---|---|---|
| train_live->raid | 0.568 | 0.563 | 0.557 | 0.549 |
| raid->train_live | 0.461 | 0.463 | 0.642 | 0.458 |
| train_live->detectrl | 0.530 | 0.490 | 0.497 | 0.471 |
| detectrl->train_live | 0.523 | 0.481 | 0.572 | 0.607 |
| train_live->choosing | 0.559 | 0.556 | 0.561 | 0.540 |
| choosing->train_live | 0.613 | 0.665 | 0.746 | 0.702 |
| train_p14->raid | 0.556 | 0.544 | 0.554 | 0.556 |
| raid->train_p14 | 0.446 | 0.449 | 0.619 | 0.451 |
| train_p14->detectrl | 0.529 | 0.481 | 0.493 | 0.496 |
| detectrl->train_p14 | 0.526 | 0.467 | 0.529 | 0.568 |
| train_p14->choosing | 0.563 | 0.551 | 0.558 | 0.564 |
| choosing->train_p14 | 0.603 | 0.647 | 0.694 | 0.675 |
| raid->detectrl (raw) | 0.438 | 0.456 | 0.562 | 0.430 |
| raid->choosing (raw) | 0.428 | 0.426 | 0.586 | 0.403 |
| detectrl->raid (raw) | 0.337 | 0.306 | 0.538 | 0.350 |
| detectrl->choosing (raw) | 0.600 | 0.574 | 0.545 | 0.664 |
| choosing->raid (raw) | 0.311 | 0.667 | 0.575 | 0.667 |
| choosing->detectrl (raw) | 0.615 | 0.599 | 0.554 | 0.690 |

## Strongest features (standardised weights, positive = AI; format + length)

- train_live, model: log_words -4.07, log_line_len_median +1.65, log_chars +1.65, other_symbol_per_1k -0.72, spaced_hyphen_per_1k +0.41, em_dash_per_1k +0.37
- train_p14, model: log_words -3.33, log_line_len_median +1.39, log_chars +1.39, other_symbol_per_1k -0.68, spaced_hyphen_per_1k +0.36, straight_apos_per_1k -0.17
- raid, raw: newlines_per_1k -1.66, ellipsis_char_per_1k +1.14, em_dash_per_1k +0.66, log_line_len_median +0.60, log_chars -0.51, nbsp_per_1k +0.49
- raid, model: non_ascii_per_1k +2.53, other_symbol_per_1k +2.06, em_dash_per_1k +1.14, curly_quote_per_1k -0.24, spaced_hyphen_per_1k +0.14, curly_apos_per_1k -0.12
- detectrl, raw: latex_quote_per_1k -2.00, log_words +0.61, ws_run3_per_1k +0.51, log_line_len_median -0.38, log_chars -0.38, double_hyphen_per_1k -0.37
- detectrl, model: latex_quote_per_1k -1.99, log_words +0.55, double_hyphen_per_1k -0.38, log_line_len_median -0.34, log_chars -0.34, other_symbol_per_1k +0.22
- choosing, raw: double_hyphen_per_1k -1.03, latex_quote_per_1k -0.75, log_words -0.49, spaced_hyphen_per_1k -0.16, double_space_per_1k -0.14, other_symbol_per_1k +0.12
- choosing, model: double_hyphen_per_1k -1.04, latex_quote_per_1k -0.75, log_words -0.51, spaced_hyphen_per_1k -0.14, other_symbol_per_1k +0.11, log_line_len_median +0.11

## Format by class

| set | view | class | n | median line length | with newline % | with double space % | curly quotes % | em dash % | non-ASCII % | median characters |
|---|---|---|---|---|---|---|---|---|---|---|
| train_live | model | ai | 11525 | 1320 | 0 | 0 | 4 | 2 | 11 | 1320 |
| train_live | model | human | 7629 | 2436 | 0 | 0 | 5 | 0 | 36 | 2436 |
| train_p14 | model | ai | 14585 | 1298 | 0 | 0 | 4 | 2 | 12 | 1298 |
| train_p14 | model | human | 10294 | 1965 | 0 | 0 | 6 | 1 | 36 | 1965 |
| raid | raw | ai | 796 | 659 | 39 | 3 | 2 | 2 | 12 | 984 |
| raid | raw | ai_edited | 9596 | 665 | 40 | 11 | 3 | 1 | 28 | 1040 |
| raid | raw | human | 113 | 75 | 100 | 49 | 0 | 0 | 0 | 1187 |
| raid | raw | human_edited | 1552 | 75 | 91 | 41 | 1 | 0 | 20 | 1173 |
| raid | model | ai | 796 | 984 | 0 | 0 | 2 | 2 | 11 | 984 |
| raid | model | ai_edited | 9596 | 972 | 0 | 0 | 3 | 1 | 11 | 972 |
| raid | model | human | 113 | 1184 | 0 | 0 | 0 | 0 | 0 | 1184 |
| raid | model | human_edited | 1552 | 1137 | 0 | 0 | 1 | 0 | 2 | 1137 |
| detectrl | raw | ai | 233 | 1002 | 0 | 3 | 0 | 1 | 11 | 1002 |
| detectrl | raw | ai_edited | 1545 | 1002 | 0 | 2 | 0 | 0 | 21 | 1002 |
| detectrl | raw | ai_polished | 217 | 1010 | 0 | 1 | 0 | 0 | 8 | 1010 |
| detectrl | raw | human | 1247 | 1083 | 0 | 5 | 0 | 0 | 2 | 1083 |
| detectrl | raw | human_edited | 649 | 1057 | 0 | 4 | 2 | 0 | 23 | 1057 |
| detectrl | raw | human_polished | 125 | 1073 | 0 | 2 | 2 | 2 | 21 | 1073 |
| detectrl | model | ai | 233 | 1002 | 0 | 0 | 0 | 1 | 11 | 1002 |
| detectrl | model | ai_edited | 1545 | 1002 | 0 | 0 | 0 | 0 | 18 | 1002 |
| detectrl | model | ai_polished | 217 | 1010 | 0 | 0 | 0 | 0 | 8 | 1010 |
| detectrl | model | human | 1247 | 1083 | 0 | 0 | 0 | 0 | 1 | 1083 |
| detectrl | model | human_edited | 649 | 1055 | 0 | 0 | 2 | 0 | 22 | 1055 |
| detectrl | model | human_polished | 125 | 1073 | 0 | 0 | 2 | 2 | 20 | 1073 |
| choosing | raw | ai | 3000 | 1031 | 0 | 2 | 0 | 0 | 8 | 1031 |
| choosing | raw | ai_edited | 5000 | 969 | 0 | 1 | 1 | 0 | 26 | 969 |
| choosing | raw | ai_polished | 1000 | 978 | 0 | 0 | 0 | 1 | 9 | 978 |
| choosing | raw | human | 1000 | 1111 | 0 | 7 | 0 | 0 | 0 | 1111 |
| choosing | raw | human_edited | 5000 | 1062 | 0 | 4 | 1 | 0 | 23 | 1062 |
| choosing | raw | human_polished | 1000 | 1099 | 0 | 1 | 1 | 0 | 18 | 1099 |
| choosing | model | ai | 3000 | 1031 | 0 | 0 | 0 | 0 | 8 | 1031 |
| choosing | model | ai_edited | 5000 | 968 | 0 | 0 | 1 | 0 | 23 | 968 |
| choosing | model | ai_polished | 1000 | 978 | 0 | 0 | 0 | 1 | 9 | 978 |
| choosing | model | human | 1000 | 1111 | 0 | 0 | 0 | 0 | 0 | 1111 |
| choosing | model | human_edited | 5000 | 1062 | 0 | 0 | 1 | 0 | 21 | 1062 |
| choosing | model | human_polished | 1000 | 1099 | 0 | 0 | 1 | 0 | 17 | 1099 |
