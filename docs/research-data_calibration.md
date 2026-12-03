# Data, training and calibration for the detectors

How the detectors' training data was assembled, how the models and thresholds were fitted,
and what they measure on held-out data. Code and the re-run command sequence:
[`research/data/`](../research/data/README.md). Provenance (URLs, licences, dates,
checksums, counts): [`research/data/manifests/provenance.json`](../research/data/manifests/provenance.json).

> **Every number in this document was measured by `pipeline.evaluate` on the data described
> here**, with its metric and sample size. Window counts are not independent observations:
> windows of one document are correlated, so confidence intervals resample documents.
> Anything not measured is marked **unmeasured**.

> **DRAFT (2026-12-02) — interim.** The final calibration (`2026.12.0`) has not been trained
> yet: Qwen generation is complete (1,500) but the held-out Phi-3.5 set is at 80 / 500. The only measured numbers so far are for the preliminary calibration
> `pre-localgen` (no long-form AI text, so window length is still confounded with the label):
> [`research/data/reports/eval_pre-localgen.md`](../research/data/reports/eval_pre-localgen.md).
> **Its adversarial rows are void**: machine-paraphrased human text was counted as human (fixed
> in the code since).
> Sections 5–7 (evaluation, thesis diagnosis, weaknesses) are not written yet.

---

## 1. Data

### 1.1 Human academic prose (written before November 2022)

| Source | What | Licence | Used for |
|---|---|---|---|
| peS2o via Common Pile (`common-pile/peS2o_filtered`, 2 of 93 shards) | Full texts of open-access papers, `created` < 2022-11-01, ≥ 1,500 words; 4,000 papers sampled with ≤ 333 per field of study (24 fields) | ODC-By collection; per-paper open licence (mostly CC-BY) | train / calib / test; 4 humanities fields held out as **unseen domain** |
| French PhD theses (`Zenodo-ML/Doctoral-Theses-France-1985-2025`) | English abstracts of theses defended before 2022; 3,000 sampled | CC-BY-4.0 | train / calib / test (real thesis prose, mostly by non-native English writers) |
| Human sides of RAID abstracts, MAGE `sci_gen`, DetectRL-X | Benchmark human texts | MIT / Apache-2.0 / MIT | as their AI counterparts |

**Why not real English thesis full texts?** No openly licensed bulk corpus of English thesis
full texts was found on the Hugging Face Hub; the one dissertation corpus with a clear licence
(German National Library, CC0) is gated behind manual approval and German. The closest open
substitute is full-text open-access papers (same register, same authors' population) plus real
thesis abstracts. Consequence: our human text is **Grobid-extracted** (clean paragraphs, maths
mostly removed), not text extracted from a thesis PDF by the app — see §6.

### 1.2 Machine-generated text with human counterparts

| Source | Generators | Domains kept | Licence | Role |
|---|---|---|---|---|
| RAID (`liamdugan/raid`, abstracts rows of the Hub parquet conversion) | 11: GPT-2, GPT-3, ChatGPT, GPT-4, Llama-2-chat, Mistral(-chat), MPT(-chat), Cohere(-chat) | arXiv abstracts (1,766 human sources) | MIT | train / calib / test; GPT-4 + Cohere-chat held out; 8 attacks |
| MAGE (`yaful/MAGE`) | 27 (OPT, LLaMA, FLAN-T5, GPT-3.5, GLM-130B, …) | `sci_gen` (scientific) for fitting; 9 other genres as unseen domain; GPT-4 OOD + paraphrase sets | Apache-2.0 | all splits (MAGE's own train/valid/test) |
| DetectRL-X (`WUJUNCHAO/DetectRL-X`, English) | DeepSeek-V3, Gemini-2.5-Flash, GPT-4o, Qwen-Max | Academic (unseen generator), News/Novel/SEO/Webtext/Wiki (unseen domain), decoder paraphrase + LLM polishing (adversarial) | MIT | **never used for fitting** |
| Local generations (this pipeline) | Qwen2.5-1.5B-Instruct (Apache-2.0); Phi-3.5-mini-instruct (MIT, **held out**) | ~550-word sections (intro, discussion, literature review, …) written from the title + abstract of a peS2o paper | model licences | long AI windows paired with their human paper |

**Why local generations.** Benchmark AI texts are short (RAID median 90–300 words) while the
app scores 400-word windows. Without long AI text, *window length alone* separates the classes
(human papers give full windows, AI abstracts give short ones) and the thresholds would be
calibrated on the wrong thing. Each generation inherits its source paper's split, so a human
paper and the AI text written from its abstract never straddle train and test.

### 1.3 Skipped or blocked

| Source | Reason |
|---|---|
| M4GT-Bench | Not on the Hub (GitHub / Google Drive only) |
| DetectRL (original) | Not on the Hub; same group's DetectRL-X used instead |
| RAID full CSVs (15.5 GB) | Only the abstracts domain is academic; 644 MB of parquet covers it |
| RAID test | Unlabelled |
| `NicolaiSivesind/human-vs-machine` | Gated (licence acceptance) |
| Ghostbuster mirrors | No licence stated |
| allenai/peS2o full (308 GB) | Too large; Common Pile subset suffices |
| German dissertations (CC0) | Gated (manual approval), German |

Total downloaded: 16.4 GB (datasets 5.7 GB + two generator models 10.7 GB), under the 20 GB budget.

---

## 2. Text normalisation and windows (the shared contract)

Implemented in [`pipeline/textnorm.py`](../research/data/pipeline/textnorm.py) (pure stdlib);
the backend must produce identical window text for the thresholds to hold.

1. Delete invisible characters (zero-width, soft hyphen, bidi controls, BOM).
2. Unicode NFKC.
3. Homoglyph folding per word: a word containing a Cyrillic/Greek/Armenian lookalike is mapped
   to Latin if it also has a Latin letter or consists only of lookalikes (genuine Greek symbols
   such as `αβγ` survive).
4. Collapse all whitespace to single spaces.
5. Windows of 400 words with 50-word overlap; the last window of a long text is anchored at the
   end (full 400 words). Each model truncates its own token ids to 512.

GPT-2 features are computed exactly as `research/spikes/runtime/common.py` (`LMFeatures`,
`reduce`), batched with padding masks. Checked against the reference on CPU fp32: MPS fp16
differs by ≤ 0.002 in mean log-likelihood and ≤ 0.02 in the Fast-DetectGPT criterion; mean
log-rank is 0.015–0.021 lower on fp16 (4 windows checked; cause not established). Features are cached once
on MPS fp16; a CPU-fp32 backend will see that small log-rank offset (**effect on thresholds
unmeasured**).

## 3. Splits

By **document** (`group_id`: a human source and everything generated from it share one),
assigned by a hash so re-runs are identical:

| Split | Contents |
|---|---|
| train (45 %) | fits TF-IDF, per-detector logistic maps and the fusion |
| calib (25 %) | **human windows only** choose the thresholds |
| test (30 %) | in-distribution test: seen fields and generators, no attack |
| unseen_domain | peS2o history / philosophy / art / law (human + local AI from them); MAGE non-scientific genres; DetectRL-X non-academic domains |
| unseen_gen | RAID GPT-4 and Cohere-chat; Phi-3.5-mini; MAGE GPT-4 OOD; DetectRL-X (GPT-4o, DeepSeek-V3, Gemini-2.5-Flash, Qwen-Max) |
| adversarial | RAID homoglyph, zero-width, whitespace, upper/lower, synonym, paraphrase, misspelling, article deletion (test-split sources only); DetectRL-X decoder paraphrase and LLM polishing (its test rows only); MAGE GPT-3.5 paraphrase |

Clean documents are deduplicated on normalised, lower-cased text (5 exact duplicates removed);
attacked copies are kept even when normalisation turns them back into the clean text — that is
the normaliser's measured effect. peS2o papers contribute ≤ 4 random windows each.

## 4. Models and calibration

| Detector | Input | Model |
|---|---|---|
| `classical_tfidf` (cheap stage) | normalised window text | TF-IDF (word 1–2-grams, sublinear tf, min_df 3, ≤ 300k features) + logistic regression (C = 4, balanced); joblib |
| `lm_features_gpt2` | mean log-likelihood, mean log-rank, mean entropy, Fast-DetectGPT criterion | standard scaler + logistic regression |
| `modernbert` | `logit` = logits[1] − logits[0] of `GeorgeDrayson/modernbert-ai-detection` | standard scaler + logistic regression (Platt scaling) |
| fusion | the three detector probabilities | logistic regression fitted on **out-of-fold** probabilities (5-fold GroupKFold on train) |

Thresholds: the smallest fused P(AI) whose false-positive rate on **human academic calib
windows** is ≤ 1 % and ≤ 5 %. Sensitivity and specificity at those thresholds are then measured
on the untouched test split with 95 % CIs from a 1,000-draw bootstrap over documents.

<!-- EVAL -->
