# Public benchmarks: RAID, MAGE and DetectRL

This page covers how to score a published calibration (2026.12.2 by default) on three public
benchmarks, so its numbers can be compared with published detectors. It scores the fused
detector and each detector alone: the fine-tuned ModernBERT, `lm_features_gpt2` and
`classical_tfidf`.

**Status (2026-12-07): run on Modal for RAID (labelled slice), MAGE (test + OOD) and DetectRL.**
RAID's hidden-label test set was not scored, and nothing was submitted to any leaderboard.
Results: `research/data/reports/bench_full-L4-2026.12.2-20261207-1954.{md,json}` (full run) and
`bench_local-2026.12.2-sample20k.{md,json}` (local 20k sanity sample). See section 7.

Code: `research/data/pipeline/bench/`. Tests: `research/data/tests/test_bench.py`.

## 1. What is measured

Each text is scored the way the app scores it:

1. **Normalise and window:** `pipeline.textnorm` cuts 400-word windows with a 50-word overlap.
2. **Skip non-prose windows:** windows with less than 50 % word-like tokens are skipped, as in
   the app's `is_scorable`.
3. **Detector features:**
   - GPT-2: log-likelihood, log-rank, entropy and the Fast-DetectGPT criterion.
   - ModernBERT: `logit[1] - logit[0]`.
   - Both truncate at 512 tokens.
4. **Calibration:** each detector's map, the TF-IDF model and the fusion all come from
   `calibration.json`.
5. **Text score:** the mean over the text's windows. `fused_max` is kept as well.

The fine-tuned ModernBERT is checked against `model_sha256` and is never replaced by the Hub
model. Identical texts are scored once.

| Metric | Meaning |
|---|---|
| AUROC, F1 at best threshold | separability; F1 is optimistic and is given for DetectRL's leaderboard |
| TPR at **benchmark** 1 % / 5 % FPR | thresholds chosen on the benchmark's own clean human texts (RAID's method); these are oracle numbers |
| RAID protocol 1 % / 5 % | per-domain thresholds on clean humans, as in RAID's `evaluate.py` |
| TPR and human FPR at **our** thresholds | the published operating points (fused only): what the app would flag |
| FPR on attacked human texts | RAID and DetectRL include paraphrased or perturbed human text labelled human |

Breakdowns, for the fused score at both kinds of threshold and AUROC for every detector:

- generator
- domain
- attack or paraphrase type
- length band (0–100, 101–200, 201–300, 301–400, >400 words)
- subset (RAID decoding, MAGE file, DetectRL file)

The report leads with the **independent** view, which drops texts that duplicate our
train, calib or calib_ood windows. The view with all texts follows it.

## 2. Datasets (verified 2026-12-07)

Sizes are measured on the pinned files unless marked.

| Benchmark | Source and pin | Licence | Scored here | Rows | Unique texts | Windows |
|---|---|---|---|---|---|---|
| RAID test | HF `liamdugan/raid` @ `865cac74`, `test.csv` (1.22 GB) | MIT | all; labels hidden (columns `id`, `generation`) | 672,000 | 594,916 | 628,530 |
| RAID labelled slice | HF `liamdugan/raid` `refs/convert/parquet`, `raid/partial-train/0000–0009.parquet` (2.37 GB, 2,270,000 of train's rows; commit recorded at download) | MIT | 100,000 sampled rows (¼ human), see §3 | 100,000 | – | ≈94,000 (estimated from RAID test's ratio) |
| MAGE | HF `yaful/MAGE` @ `342663f0`: `test.csv`, `test_ood_set_gpt.csv`, `test_ood_set_gpt_para.csv` | Apache-2.0 | test + both OOD testbeds; the para file's humans repeat the OOD humans and are dropped | 59,981 | 59,981 | 73,410 |
| DetectRL | GitHub `NLP2CT/DetectRL` @ `3472f0ae`, all 52 `Benchmark/Benchmark_Data/**/*_test.json` | **none stated** (no LICENSE file) | every test file; `Tasks/` holds copies | 84,676 | 48,586 | 48,718 |

Notes:

- **RAID train size:** the full `train.csv` is 11.8 GB. The Hub only converted part of it, and
  its 2,270,000 rows are what the slice samples from. By file size, full train is about 6.5M
  rows (estimate).
- **MAGE `test.csv`:** it parses to 56,819 rows with Python's `csv` module and with pandas.
  The Hub viewer reports 60,743 for its own parse, which is not used here. With the two OOD
  files, the total is 59,981.
- **DetectRL licence:** the repository has no licence file. Use it for evaluation only and do
  not redistribute its texts. No texts leave the run anyway: only ids and scores do.
- **DetectRL contents:**
  - Human rows give their genre in `data_type`: arXiv abstracts, XSum, WritingPrompts or Yelp
    reviews.
  - AI rows give their generator in `llm_type` (ChatGPT, Claude-instant, Google-PaLM,
    Llama-2-70b) and their prompt or attack in `data_type`.
  - 8,064 rows are human text that was paraphrased or perturbed and is still labelled human.
    They are reported as "attacked humans".

## 3. Leakage controls

| Check | How | Status |
|---|---|---|
| (a) MAGE: score only MAGE test | Our corpus put MAGE train in our training split and MAGE valid in calibration (`pipeline.splits`). Only `test.csv` and the two OOD files are loaded. | done in code |
| (a) Exact and near duplicates against our windows | `pipeline.bench.leak` hashes every window of our `windows.parquet` (all splits) and records each window's split; the 2026.12.2 threshold-choosing humans are marked `calib_ood`. The index holds sha1 of the lower-cased text plus MinHash (32 permutations, word 5-grams). A benchmark text is flagged when any of its windows is an exact match, or an LSH candidate with estimated Jaccard ≥ 0.7. Texts matching train, calib or calib_ood are left out of the `independent` view. | code ready; **index not built yet** (needs the SSD) |
| (b) What the base ModernBERT saw | Model card, and the authors' repository `GeorgeDrayson/model_collapse`: "trained on the MAGE dataset"; `datasets: yaful/MAGE`. The authors also publish a separate `modernbert-ai-detection-raid-mage`, which we do **not** use. Which MAGE split they trained on is not stated, so all of MAGE counts as seen. | **MAGE is not independent** for ModernBERT, and therefore not for the fusion. RAID and DetectRL are independent of the base model. |
| (b) What our own fitting saw | Our fine-tune, maps and fusion used RAID train `abstracts` (sources in our train split), MAGE train, and DetectRL-X (evaluation only, except half its unseen-domain humans, which set the 2026.12.2 thresholds). | The RAID slice drops RAID abstracts whose source is not in our test split. RAID test shares domains and generators with RAID train, so its abstracts domain is in-distribution for us. |
| (c) RAID's hidden test labels | Accuracy is measured on the labelled RAID slice (§2). For the official test set, `python -m pipeline.bench.run raid-predictions` writes RAID's leaderboard format (`[{"id", "score"}]`, every test id; unscorable texts get 0.0 and are counted). | **Nothing is submitted.** Submitting means opening a pull request on `liamdugan/raid` with a `metadata.json` that asks for contact information. That is the user's decision. |

Measured on public data alone (no SSD), DetectRL shares texts with MAGE, which is a source our
corpus sampled from. See §6.

## 4. How to run

All commands run from `research/data`.

**One-off, local (needs the SSD):** build the leak index. It holds hashes only, about 11 MB.

```bash
.venv/bin/python -m pipeline.bench.leak build
```

**(i) Local sample on the Mac** (MPS, no Modal). It reads the published calibration and the
weights on the SSD, downloads MAGE test, DetectRL and one RAID parquet file (about 240 MB) to
`<SSD>/bench_cache`, and writes `reports/bench_<run>.{json,md}`.

```bash
.venv/bin/python -m pipeline.bench.run local --calibration 2026.12.2 --sample 20000
```

**(ii) Modal timing test:** one L4 and 2,000 texts per benchmark. It refuses to start unless
its hard ceiling, about $0.77, fits `--max-usd`. It writes `reports/bench_timing_L4.json`.

```bash
.venv/bin/modal run -m pipeline.bench.modal_app --mode timing --sample 2000 --max-usd 1
```

**(iii) Full run:** all four benchmarks on up to 4 L4s. It refuses unless the timing
projection × 1.25 and the hard ceiling both fit `--max-usd`. To resume an interrupted run,
repeat the command with `--run-id <id>`.

```bash
.venv/bin/modal run -m pipeline.bench.modal_app --mode full --gpus 4 --max-usd 10
```

**Afterwards:**

```bash
.venv/bin/python -m pipeline.bench.run report --run-dir <dir>
```

```bash
.venv/bin/python -m pipeline.bench.run raid-predictions --run-dir <dir>
```

```bash
.venv/bin/python -m pipeline.bench.run compare <local-run-dir> <modal-run-dir>
```

`compare` checks parity between the Mac's MPS scores and Modal's CUDA scores on shared texts;
the calibration was fitted on MPS fp16 features. Add `--fetch-scores` to the Modal command to
download per-text scores (ids and scores, no text) and the RAID predictions file to
`<SSD>/bench/runs/<id>/`.

**What leaves the Mac:**

- the published `calibration.json` and `classical_tfidf.joblib` (read-only copies)
- the fine-tuned ModernBERT folder (sha256-checked)
- the leak index (hashes only)

Benchmarks are downloaded inside Modal from their pinned sources. Nothing from the thesis or
the notes is involved. The Modal volume `aidetect-bench` keeps data and weights between runs
so a run can resume. Remove it with `modal volume delete aidetect-bench`.

## 5. Spend guard and cost projection

`pipeline.bench.budget` enforces the following:

- `--max-usd` is required.
- Every Modal call has a hard timeout: prepare runs 45 min on 4 CPUs, each shard has its own
  timeout, and model loading has a 10 min `startup_timeout`.
- The launcher refuses to start unless shards × shard timeout × rate, plus prepare, plus model
  loads, fits `--max-usd`. This ceiling holds whatever the throughput turns out to be.
- The full run requires the timing test's throughput on the same GPU type, and refuses if the
  projection × 1.25 exceeds `--max-usd`. A refusal prints the smallest `--max-usd` that would
  pass.
- Before prepare, a first check uses the window counts measured in §2. A second check, after
  prepare, uses the exact counts.
- While running, the launcher adds up the measured seconds and stops submitting shards when the
  measured spend plus the worst case of the shards still running would pass `--max-usd`.

**Prices** (modal.com/pricing, read 2026-12-07):

- L4 $0.000206/s
- CPU $0.0000131 per core per second
- memory $0.00000222 per GiB per second

A scoring container with an L4, 4 CPUs and 16 GiB costs **$0.000294/s ($1.06/h)**.

**Projection at L4.** Throughput is not measured yet; the timing test measures it. The
fine-tune trained at 46 windows/s (forward and backward); inference on both models is assumed
at 40 to 160 windows/s.

| Benchmark | Windows | Cost at 40 w/s | **Cost at 80 w/s** | Cost at 160 w/s |
|---|---|---|---|---|
| RAID test | 628,530 | $4.62 | **$2.31** | $1.15 |
| RAID labelled slice (100k) | ≈94,000 | $0.69 | **$0.35** | $0.17 |
| MAGE test + OOD | 73,410 | $0.54 | **$0.27** | $0.13 |
| DetectRL | 48,718 | $0.36 | **$0.18** | $0.09 |
| Prepare (CPU) and 4 model loads | – | ≈$0.2 | **≈$0.2** | ≈$0.2 |
| **Total** | ≈845,000 | **≈$6.4** | **≈$3.3** | **≈$1.8** |

Every shard is allowed to run twice its projected time. Because of that, the hard ceiling is
about 2.5 times the projection, and `--max-usd` has to cover the ceiling rather than the
projection. The smallest `--max-usd` that passes is about:

| Throughput | Smallest `--max-usd` |
|---|---|
| 160 w/s | $5.60 |
| 80 w/s | $8.83 |
| 40 w/s | $15.29 |

The timing test's ceiling is $0.77, and its expected cost is a few cents. RAID test alone is
about 70 % of the cost; leave it out with `--benches raid_slice,mage,detectrl`.

## 6. Leakage findings so far

- **Base model:** the ModernBERT base model was trained on MAGE, so MAGE numbers are not
  independent. The authors' RAID-trained variant is not the one we use.
- **Our own fitting:** we used RAID train abstracts, MAGE train and MAGE valid. The RAID slice
  and the MAGE loader exclude them.
- **DetectRL against MAGE**, all splits (public data only, measured 2026-12-08):
  - 0 of 48,586 unique DetectRL texts are exact copies of a MAGE window.
  - 277 (0.57 %) are near duplicates (estimated Jaccard ≥ 0.7): 128 human and 149 AI.
  - They are concentrated in Yelp human reviews (2.2 %) and XSum human texts (0.7 %).
  - Our corpus took only a sample of MAGE train and valid, so DetectRL's overlap with our own
    windows can be no higher than this. The leak index measures the real figure and leaves
    those texts out of the `independent` view.
- **Against our own windows:** the leak index needs the SSD; it is the first step of the next
  session.

## 7. Results of the first run (2026-12-07, calibration 2026.12.2)

**Cost and speed (metered by `modal billing report`):** timing test $0.057, a first full
attempt that failed in prepare $0.001, and the full run $1.176. That is **$1.23 in total**,
against a $10 cap. The L4 ran at 61.5 windows/s with a 19 s model load. The full run scored
230,513 windows in 13 shards on 4 L4s, about 16 minutes of wall time.

Scored: RAID slice 99,999 rows (10 partial-train files, so only the domains abstracts, books,
news and poetry), MAGE 59,981, DetectRL 84,676. Leak index exclusions from the `independent`
view (texts matching our train, calib or calib_ood windows): DetectRL 147, MAGE 241, RAID 244.

Independent view, fused score:

| Benchmark | AUROC fused / ModernBERT / GPT-2 / TF-IDF | TPR @ bench 1% / 5% | Ours 1 %: TPR / human FPR | Ours 5 %: TPR / human FPR |
|---|---|---|---|---|
| DetectRL | 0.913 / 0.933 / 0.723 / 0.704 | 67.7 / 79.1% | 22.5 / 0.2% | 66.9 / 0.9% |
| MAGE (**not independent**) | 0.914 / 0.944 / 0.633 / 0.591 | 14.4 / 73.3% | 23.0 / 1.8% | 76.6 / 6.0% |
| RAID slice | 0.964 / 0.979 / 0.753 / 0.750 | 81.8 / 92.0% | 34.7 / 0.3% | 86.5 / 1.5% |

Findings:
- ModernBERT alone beats the fusion on AUROC and on TPR at both FPRs on all three benchmarks.
  The two weaker detectors pull the fused score down.
- Our published thresholds are conservative on these benchmarks. The 1 % point gives 0.2–1.8 %
  human FPR, but only 23–35 % TPR.
- Weak spots: back-translation paraphrase (DetectRL AUROC 0.65), GPT-4 paraphrase (MAGE 0.64),
  RAID paraphrase (attacked-human FPR 4.6 / 15.1 %), human text polished by an LLM (DetectRL
  human FPR 8–11 / 24–36 %, arguably a labelling question), Claude-instant (0.85), and texts
  under 100 words (human FPR 3.6–4.4 % at our 1 % point).
- MAGE `human_para` (human text paraphrased by GPT-4 and labelled AI by MAGE) scores at chance
  (AUROC 0.50).

## 8. Re-score with calibration 2026.12.3 (ModernBERT-only verdict, published 2026-12-08)

**How:** ModernBERT's raw logit and the heuristic score were computed once per benchmark window
(`pipeline.bench.logits` on the Mac for DetectRL; `pipeline.bench.modal_logits` on Modal for
MAGE and RAID: 181,443 windows on 4 L4s, **$0.40 metered**). Any calibration can then be
applied offline with `pipeline.bench.rescore`, which costs nothing. The ModernBERT-alone AUROCs
match the 2026.12.2 run exactly (0.933 / 0.944 / 0.979), so the re-score reproduces the earlier
scores. The leak index now also counts the new threshold windows (`calib_x`). That excludes 5,
5 and 14 more texts than before.

Full tables: `research/data/reports/bench_offline-2026.12.3.md`. Old against new:
`reports/bench_compare_2026.12.2_vs_2026.12.3.md`. Threshold rules:
`reports/bench_threshold_options_2026.12.3.md`.

| Benchmark (independent) | AUROC fused | Ours 1 %: TPR, human FPR | Ours 5 %: TPR, human FPR |
|---|---|---|---|
| DetectRL | 0.913 → 0.933 | 22.5 → 26.2 %, 0.2 → 0.0 % | 66.9 → 52.4 %, 0.9 → 0.1 % |
| MAGE (**not independent**) | 0.914 → 0.944 | 23.0 → 30.7 %, 1.8 → 0.1 % | 76.6 → 61.1 %, 6.0 → 1.0 % |
| RAID slice | 0.964 → 0.979 | 34.7 → 46.2 %, 0.3 → 0.0 % | 86.5 → 77.4 %, 1.5 → 0.4 % |

Better: AUROC on all three, TPR at the 1 % point, and human FPR everywhere. Polished human text
in DetectRL falls from 8.0 / 23.4 % to 4.4 / 11.3 %; RAID paraphrased humans from 4.6 / 15.1 %
to 0.2 / 4.7 %; short MAGE humans from 3.6 / 11.3 % to 0.1 / 1.7 %.

Worse:
- TPR at the 5 % point drops by 9–16 points.
- On the weak spots, TPR is lower at both points:
  - back-translation 4.8 / 13.3 % → 1.3 / 6.1 %
  - Claude-instant 16.8 / 42.6 % → 8.1 / 26.7 %
  - texts of 0–100 words (DetectRL) 33.4 / 68.9 % → 22.0 / 47.5 %
- DetectRL's "paraphrase attacks, human" subset gets a higher human FPR at the 1 % point:
  10.8 → 13.6 %.

The cause is the thresholds, not the model. They now have to hold on human SEO and webtext text,
which ModernBERT scores high. The benchmark humans are far easier than that, so on them the
new thresholds give almost no false positives.

## 9. Academic subsets (calibration 2026.12.4, staging)

`pipeline.bench.academic` cuts the saved per-text scores to the academic subsets: RAID
`abstracts`, DetectRL `arxiv` (genre recovered by `pipeline.bench.detectrl_domain`), and MAGE
`sci_gen` and `pubmed`. It compares two calibrations at their own thresholds and adds the
non-academic human rows as the price. No model is run. Results and discussion:
`docs/research-data_calibration.md` §10; full tables in
`research/data/reports/academic_2026.12.3_vs_2026.12.4.md`.

The second fine-tune (`2026.12.5`, staging only) has different weights. Its benchmark logits
were scored on Modal for the academic subsets only (`modal_logits --scope`, 38,649 windows),
then re-scored offline (`rescore --logits-dir`) with a leak index that includes the new
training windows. The report compares the two models on the texts kept by both runs:
`research/data/reports/academic_2026.12.4_vs_2026.12.5.md`; discussion in
`docs/research-data_calibration.md` §11.
