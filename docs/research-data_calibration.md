# Data, training and calibration for the detectors

How the detectors' training data was assembled, how the models and thresholds were fitted,
and what they measure on held-out data. Code and the re-run command sequence:
[`research/data/`](../research/data/README.md). Provenance (URLs, licences, dates,
checksums, counts): [`research/data/manifests/provenance.json`](../research/data/manifests/provenance.json).

> **Every number in this document was measured by `pipeline.evaluate` on the data described
> here**, with its metric and sample size. Window counts are not independent observations:
> windows of one document are correlated, so confidence intervals resample documents.
> Anything not measured is marked **unmeasured**.

> **Calibration `2026.12.0` (2026-12-05).** Trained, evaluated, validated against the contract
> and published to `<SSD>/calibration/2026.12.0/`. Full tables:
> [`research/data/reports/eval_2026.12.0.md`](../research/data/reports/eval_2026.12.0.md).
> **Bottom line (§7): recalibration is not enough.** Long academic windows are detected well;
> short passages and informal text from current models are not (the user's AI notes: 0 of 6).
> The earlier interim calibration `pre-localgen` is superseded; its adversarial rows were void.
>
> **Calibration `2026.12.1` (2026-12-05, staging only, §8).** It uses our ModernBERT fine-tune
> (one Modal L4, 836 s, $0.22 metered). Held-out Grok-4.3 TPR at 1 % FPR goes from 50.6 % to
> 93.7 % (academic), and DetectRL-X recall at 5 % goes from 54 % to 99 %. Three things still
> miss: short windows (Grok 29.9 % at 0–100 words, against a 40 % target), human false positives
> on unfamiliar text (thesis 14.7 % at the 5 % threshold), and the AI notes (still 0 of 6). It is
> not published until the app can load local weights (§8.5).
>
> **Calibration `2026.12.2` (2026-12-05, published to `<SSD>/calibration/` on the user's approval; needs an app build with the local-weights loader, PR #1 `6abd6d0`; §8.7).** The same models as 2026.12.1,
> but the thresholds must also hold on half of the unseen-domain human documents. Held-out
> unfamiliar human FPR is back to 1.2 % / 4.7 % (2026.12.0: 1.0 % / 4.5 %), with detection far
> above 2026.12.0. The thesis, scored as a pure test, is at 6.7 % (target 5 % or fewer). The
> notes are still 0 of 6, and short-window recall at an honest 1 % FPR is no better than in 2026.12.0.
> 2026.12.0 stays published as the fallback; 2026.12.1 stays in staging and is not to be published.
>
> **Calibration `2026.12.3` (2026-12-08, published to `<SSD>/calibration/2026.12.3/` on the user's approval, §9).** The verdict comes from the
> fine-tuned ModernBERT alone (same weights, sha256 `82ccbfc2…`); GPT-2 and TF-IDF are out of
> the fusion. Thresholds must also hold on 6,726 extra human windows in five genres no benchmark
> uses (DetectRL-X news, novel, SEO, webtext, wiki). That makes them **stricter**, not looser:
> human SEO and webtext text scores high on ModernBERT. AUROC improves on every held-out set; TPR
> at the operating points falls on our own test sets. 2026.12.0 and 2026.12.2 stay published as fallbacks.
>
> **Calibration `2026.12.4` (2026-12-10, published to `<SSD>/calibration/2026.12.4/` on the user's approval, §10.6).** Scope narrowed to academic text
> (papers, theses, articles) at the user's request. Same ModernBERT weights and the same
> ModernBERT-only fusion as 2026.12.3; only the thresholds change. They are tuned on academic
> human text alone, one pool per academic source (the stricter wins): 1 % → 0.9855, 5 % → 0.9566.
> On academic text TPR rises at both points and human FPR holds the promise except on short
> passages and polished or paraphrased human text (§10.3); on
> webtext and SEO it does not hold (§10.4). 2026.12.0, 2026.12.2 and 2026.12.3 stay as fallbacks.
>
> **Calibration `2026.12.5` (2026-12-11, staging only, §11).** A second ModernBERT fine-tune on
> English academic text, with new dated human papers (all ≤ 2021) and 2,714 new generations:
> sections, thorough rewrites, paraphrases, back-translations, and lightly polished human
> paragraphs labelled human. On our own held-out academic sets it gains a lot (rewrites
> 37.5 % → 59.6 % TPR at 1 %). **On the independent benchmarks it is slightly worse almost
> everywhere** (DetectRL arXiv TPR at 1 % 61.8 % → 57.0 %; back-translated 10.3 % → 2.8 %;
> LLM-polished human FPR at 1 % 6.2 % → 14.6 %). Not published; 2026.12.4 stays the
> recommended version.

---

## 1. Data

### 1.1 Human academic prose (written before November 2022)

| Source | What | Licence | Used for |
|---|---|---|---|
| peS2o via Common Pile (`common-pile/peS2o_filtered`, 2 of 93 shards) | Full texts of open-access papers, `created` < 2022-11-01, ≥ 1,500 words; 4,000 papers sampled with ≤ 333 per field of study (24 fields) | ODC-By collection; per-paper open licence (CC-BY 3,780; CC-BY-SA 185; CC0 27; public domain 8) | train / calib / test; 4 humanities fields held out as **unseen domain** |
| French PhD theses (`Zenodo-ML/Doctoral-Theses-France-1985-2025`) | English abstracts of theses defended before 2022; 3,000 sampled | CC-BY-4.0 | train / calib / test (real thesis prose, mostly by non-native English writers) |
| Human sides of RAID abstracts, MAGE `sci_gen`, DetectRL-X | Benchmark human texts | MIT / Apache-2.0 / MIT | as their AI counterparts |
| MAGE informal genres (ELI5, CMV, WritingPrompts, TL;DR from Reddit; Yelp; ROCStories) | Human side of the **informal** register: 1,774 texts sampled from MAGE train / valid / test, length-matched to the informal AI texts (median 155 vs 152 words); all sources predate 2023 | Apache-2.0 | train / calib / test (MAGE's own split) |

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
| Local generations (this pipeline) | Qwen2.5-1.5B-Instruct 1,500 (Apache-2.0); Phi-3.5-mini-instruct 80 (MIT, **held out**; run stopped at 80) | ~550-word sections (intro, discussion, literature review, …) written from the title + abstract of a peS2o paper | model licences | long AI windows paired with their human paper |
| API generations, academic (Poe, 2026-12-04) | `gpt-5.4-mini` 603, `gemini-3.8-flash` 600, `claude-haiku-5.5` 599, `llama-4-maverick` 600; **`grok-4.3` 405 held out** | same prompts as the local generations; 40 % ask for 80 / 150 / 250 words instead of 550 | provider terms (not reviewed) | modern generators, short and long |
| API generations, informal (Poe, 2026-12-04) | `gpt-5.4` 270, `claude-sonnet-5.5` 240; **`grok-4.3` 55 held out** | notes, study notes, summaries, how-tos, e-mails, diary-style reflections on everyday topics written in `pipeline/informal.py`; 40–400 words, plain / bulleted / headed | provider terms (not reviewed) | the informal register (§5.3) |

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
API generation: 281,784 Poe points for 3,372 texts (record:
[`reports/api_generation.md`](../research/data/reports/api_generation.md)). Only titles and
abstracts of open-access papers and self-written everyday topics were sent. Mistral Large 4,
Kimi K2.6 and Gemini 3.1 Pro were tried and dropped: hidden reasoning used the whole output
budget and no text came back.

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
| unseen_gen | RAID GPT-4 and Cohere-chat; Phi-3.5-mini; **Grok-4.3** (academic and informal); MAGE GPT-4 OOD; DetectRL-X (GPT-4o, DeepSeek-V3, Gemini-2.5-Flash, Qwen-Max) |
| adversarial | RAID homoglyph, zero-width, whitespace, upper/lower, synonym, paraphrase, misspelling, article deletion (test-split sources only); DetectRL-X decoder paraphrase and LLM polishing (its test rows only); MAGE GPT-3.5 paraphrase |

`grok-4.3` (both batches), Phi-3.5, RAID GPT-4 / Cohere-chat, MAGE GPT-4 OOD and DetectRL-X are
never fitted on. The six MAGE informal genres are now **seen** (train / calib / test); the other
MAGE genres stay unseen-domain.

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

Thresholds: for each register (academic, informal) the smallest fused P(AI) whose
false-positive rate on that register's **human calib windows** is ≤ 1 % and ≤ 5 %; the stricter
of the two is used (`calib_fpr_by_register` in the JSON). Sensitivity and specificity at those
thresholds are then measured on the untouched test split (academic + informal) with 95 % CIs
from a 1,000-draw bootstrap over documents.

Result (`2026.12.0`, 25,647 training windows, 60 % AI; calib humans 5,530 academic + 453
informal windows): thresholds **0.937 (1 %)** and **0.542 (5 %)**; fusion
`P = sigmoid(−8.00 + 1.63·P_gpt2 + 5.75·P_modernbert + 8.96·P_tfidf)`. Out-of-fold AUROC on train:
TF-IDF 0.968–0.973, ModernBERT 0.844–0.864, GPT-2 0.711–0.734. The academic threshold is the
binding one in both cases (informal calib FPR at it: 0.2 % and 0.9 %).

Contract check: `pipeline.validate --rescore 2000` passes (max |ΔP| 1.3 × 10⁻⁷ re-scoring from
JSON + joblib), and the app's own `parse_calibration` (PR #1, `c795592`) loads it with
`calibrated = True`, no missing detectors and `cascade_tfidf` ignored (cascade off, fail-safe).

---

## 5. Evaluation (`2026.12.0`)

Windows (not documents) are counted; CIs resample documents. "TPR @1 %" means at the
calibrated 1 % threshold (0.937), "@5 %" at the 5 % threshold (0.542). FPR is measured, not
assumed. Generated by `pipeline.evaluate`; every table: `reports/eval_2026.12.0.md`.

### 5.1 Main test sets, fused model

| Test set | n human | n AI | AUROC | TPR @1 % | FPR @1 % | TPR @5 % | FPR @5 % |
|---|---|---|---|---|---|---|---|
| In-domain academic, all lengths | 6,437 | 7,478 | 0.982 | 79.4 % | 0.8 % | 91.8 % | 4.8 % |
| In-domain academic, full 400-word windows | 4,094 | 1,997 | 0.985 | 75.1 % | 0.3 % | 89.5 % | 2.0 % |
| Academic + informal (the operating-point set) | 6,904 | 8,532 | 0.967 | 71.0 % | 0.7 % | 84.4 % | 4.6 % |
| Informal register | 467 | 1,054 | 0.949 | 11.6 % | 0.0 % | 32.2 % | 1.7 % |
| Unseen generators (all) | 9,932 | 6,298 | 0.953 | 50.5 % | 0.6 % | 72.5 % | 3.5 % |
| Unseen generators, full academic windows | 4,094 | 753 | 0.980 | 66.5 % | 0.3 % | 84.7 % | 2.0 % |
| **Grok-4.3 academic (held out)** | 6,437 | 542 | 0.943 | 50.6 % | 0.8 % | 73.8 % | 4.8 % |
| **Grok-4.3 informal (held out)** | 467 | 55 | 0.967 | 38.2 % | 0.0 % | 65.5 % | 1.7 % |
| Unseen academic fields (history, philosophy, art, law) | 2,744 | 1,124 | 0.966 | 54.1 % | 0.1 % | 72.9 % | 0.9 % |
| Unseen domain (all, incl. non-academic genres) | 5,088 | 3,592 | 0.826 | 24.1 % | 0.7 % | 43.8 % | 4.3 % |
| Adversarial (attacked AI and human) | 10,070 | 12,261 | 0.855 | 57.6 % | 1.4 % | 69.9 % | 7.0 % |

Per detector on the in-domain set (AUROC / TPR @1 % / ECE): TF-IDF 0.966 / 61.9 % / 0.037;
GPT-2 LM features 0.747 / 4.7 % / 0.115; ModernBERT 0.833 / 3.1 % / 0.082; fused 0.982 /
79.4 % / 0.009. The fusion is mostly TF-IDF (coefficient 8.96 vs 5.75 and 1.63). On Grok-4.3 the
GPT-2 detector is *inverted* (AUROC 0.255 academic, 0.288 informal): current models' text is
less predictable for GPT-2 than the training generators'.

### 5.2 By generator (AI windows, TPR at the fused thresholds)

| Generator | split | n | TPR @1 % | TPR @5 % |
|---|---|---|---|---|
| Qwen2.5-1.5B (local) | test | 675 | 92.9 % | 97.9 % |
| Llama 4 Maverick | test | 242 | 85.5 % | 96.7 % |
| Gemini 3.8 Flash | test | 224 | 53.1 % | 85.7 % |
| GPT-5.4-mini | test | 268 | 52.2 % | 80.2 % |
| Claude Haiku 5.5 | test | 226 | 16.4 % | 43.4 % |
| GPT-5.4, informal | test | 83 | 21.7 % | 54.2 % |
| Claude Sonnet 5.5, informal | test | 60 | 23.3 % | 48.3 % |
| Grok-4.3 academic | unseen_gen | 542 | 50.6 % | 73.8 % |
| Grok-4.3 informal | unseen_gen | 55 | 38.2 % | 65.5 % |
| Phi-3.5-mini | unseen_gen | 159 | 100 % | 100 % |
| DetectRL-X Qwen-Max | unseen_gen | 803 | 55.0 % | 81.8 % |
| DetectRL-X DeepSeek-V3 | unseen_gen | 651 | 41.5 % | 67.1 % |
| DetectRL-X GPT-4o | unseen_gen | 650 | 33.4 % | 62.3 % |
| DetectRL-X Gemini-2.5-Flash | unseen_gen | 653 | 8.0 % | 46.1 % |
| MAGE GPT-4 (OOD) | unseen_gen | 805 | 10.3 % | 33.8 % |

### 5.3 Informal register and window length

Informal test humans are almost never flagged (FPR 0.0 % @1 %, 1.7 % @5 %; by genre @5 %: CMV
0.0 %, Yelp 0.0 %, ELI5 1.1 %, WritingPrompts 1.2 %, TL;DR 7.2 %). The models separate the
classes (fused AUROC 0.957 for current-model informal AI vs informal humans), but the thresholds
are set by academic humans, so informal recall is low.

By window length (test, academic + informal; Grok rows use the same humans):

| Words | n human | n AI | AUROC | TPR @1 % | FPR @1 % | TPR @5 % | FPR @5 % | Grok TPR @1 % / @5 % (n) |
|---|---|---|---|---|---|---|---|---|
| 40–100 | 249 | 1,639 | 0.916 | 65.4 % | 2.8 % | 82.3 % | **19.3 %** | 11.9 % / 46.3 % (67) |
| 101–200 | 1,513 | 2,751 | 0.963 | 77.9 % | 1.5 % | 88.6 % | 10.0 % | 25.9 % / 56.5 % (85) |
| 201–300 | 870 | 1,019 | 0.975 | 70.0 % | 0.7 % | 83.3 % | 3.6 % | 41.8 % / 70.1 % (67) |
| 301–399 | 148 | 830 | 0.990 | 72.4 % | 0.7 % | 84.3 % | 1.4 % | 57.4 % / 79.2 % (101) |
| 400 | 4,124 | 2,293 | 0.969 | 66.7 % | 0.3 % | 81.4 % | 2.0 % | 64.6 % / 83.0 % (277) |

Short human **academic** windows are over-flagged (≤ 100 words: 33.9 % @5 %, mostly MAGE
`sci_gen` abstracts; 101–200: 11.4 %), while short AI recall on the training generators looks
high because those AI windows include old benchmark generators. With honest per-band thresholds
(chosen on calib humans per length band, stricter register), modern AI recall at ≤ 100 words
is 2–15 % and at 101–200 words 6–41 %:

| Band | target | threshold | test FPR academic / informal | TPR Poe informal | TPR Poe academic | TPR Grok (n) |
|---|---|---|---|---|---|---|
| ≤ 100 | 1 % | 0.991 | 0.0 % / 0.0 % | 2.1 % | 11.1 % | 1.5 % (67) |
| ≤ 100 | 5 % | 0.981 | 2.4 % / 0.0 % | 10.6 % | 14.8 % | 6.0 % (67) |
| 101–200 | 5 % | 0.798 | 4.9 % / 0.5 % | 30.6 % | 41.1 % | 37.6 % (85) |
| 201–300 | 5 % | 0.536 | 4.1 % / 0.0 % | 41.4 % | 69.6 % | 70.1 % (67) |
| 301–400 | 5 % | 0.222 | 6.1 % / 0.0 % | 66.7 % | 90.0 % | 91.0 % (378) |

(Poe academic excludes Qwen; this table is an analysis, not in the published JSON.)

### 5.4 Human false positives by domain (fused, @5 % threshold, 95 % CI)

French thesis abstracts 0.2 % (0.0–0.5, 974 windows); peS2o mathematics 4.7 % (1.9–7.3),
physics 3.5 % (1.3–6.6), engineering 5.0 % (1.5–9.0), computer science 8.6 % (4.3–14.2);
unseen fields history 0.1 %, philosophy 1.2 %; RAID arXiv abstracts 12.1 % (9.2–15.0); MAGE
`sci_gen` 15.9 % (13.6–18.3); DetectRL-X news 0.2 %.

### 5.5 Cheap vs expensive stages

TF-IDF vs fused flags at 5 %: agreement 90.2 %, Cohen κ 0.805 (in-domain). TF-IDF vs ModernBERT:
κ 0.047; vs GPT-2: κ 0.243. Cascade (`cascade_tfidf`: low 0.171 = 1 % of calib AI below, high 0.900 = 0.5 % calib human FPR):
39.7 % of in-domain windows go to the expensive stage, TPR 80.1 % / FPR 1.0 % at the 1 % threshold
(fused only: 79.4 % / 0.8 %); unseen generators 55.5 % / 0.7 % (fused only 50.5 % / 0.6 %).

## 6. The user's two documents (read-only)

Windows from the app's own extractor (PR #1), scored with `pipeline.diagnose` against
`2026.12.0`; nothing from either document entered the datasets, git or any API.

**AI-written notes** (6 passages, 48–238 words): **0 of 6 caught** at either threshold. Fused
P(AI) 0.001–0.021 (5 % threshold 0.542). All three detectors call them human: TF-IDF 0.03–0.26,
ModernBERT 0.02–0.44, GPT-2 0.12–0.42.

**Human thesis** (163 windows, 162 of 400 words): **3.1 % likely AI** (≥ 0.937) and **9.2 %
uncertain** (0.542–0.937); median P(AI) 0.116. Expected on human academic 400-word test windows:
0.3 % and 1.7 %, so the thesis is still over-flagged about 4–6× (maths-heavy PDF text, closest to
the peS2o CS / engineering rows above). Earlier on the same PDF the app's uncalibrated defaults
gave 21.5 % likely AI and 57.7 % uncertain.

## 7. Known weaknesses, and what would fix them

**Recalibration is not enough for the user's use case.** With the detectors frozen (GPT-2
features, an off-the-shelf ModernBERT detector, TF-IDF), current models are detected reliably
only in long academic windows (301–400 words: 90–91 % TPR for Poe academic and Grok-4.3 at a 5 % per-band FPR). Short passages
(≤ 200 words) and informal text from current models are mostly missed, and the user's notes are
missed completely. No threshold choice fixes this: §5.3 shows the separation is not there.

1. **Short text.** Human academic windows ≤ 100 words are flagged at 33.9 % (5 % threshold),
   and modern-AI recall there is ≤ 15 % at an honest threshold. Fix: fine-tune (below) plus
   length-band operating points in the contract.
2. **Informal register.** Thresholds are bound by academic humans; informal recall is 32 % @5 %.
   Fix: fine-tuning on the informal class; optionally register-aware thresholds (the app would
   need to know or estimate the register).
3. **Source artefacts in TF-IDF.** Top AI features include "abstract", "arxiv", "paper"; top
   human features "table", "figure", "et al", "thesis". Long human text comes from Grobid papers
   and thesis abstracts, and the generation prompts mention papers. A thesis mentioning "table"
   or "figure" looks more human for this reason alone. Fix: mask these tokens or train on
   section text with figure/table references removed on both sides.
4. **GPT-2 features are near-useless on current models** (inverted on Grok-4.3) and add little
   to the fusion. Fix: drop them or replace them in a fine-tuned model.
5. **Human academic text is Grobid-extracted**, not PDF-extracted by the app; the thesis
   over-flagging (§6) is partly that domain gap. Fix: human thesis PDFs run through the app's
   own extractor (needs openly licensed English theses; none found on the Hub, §1.1).
6. **Small sets.** Grok informal n = 55, Phi n = 80 documents, one AI document and one human
   document from the user. MPS-fp16 vs CPU-fp32 feature offset: **unmeasured** in thresholds.
7. **Calibration error** on informal text is high (fused ECE 0.413): P(AI) there is not a
   probability.

### Fine-tuning proposal (as written before the run; the result is §8)

- **Model:** fine-tune `GeorgeDrayson/modernbert-ai-detection` (149.6 M parameters) end to end
  as a binary classifier; keep TF-IDF as the cheap stage; drop or keep GPT-2 in the fusion by
  measured gain.
- **Data:** the existing train split only (25,647 windows: Poe academic and informal, Qwen,
  MAGE/RAID; peS2o, thesis abstracts and MAGE informal humans), plus random 40–200-word crops of
  every long window on both sides so short text is seen in training. Held out exactly as now:
  Grok-4.3, Phi-3.5, DetectRL-X, MAGE GPT-4, RAID GPT-4 / Cohere, unseen fields. Thresholds from
  calib humans, per length band and register (contract addition: `operating_points` keyed by
  length band; the backend picks the band by window word count).
- **Runtime on this Mac (measured, MPS bf16 autocast, 8 steps):** 1.46 s per step at batch 16 ×
  512 tokens (10.9 windows/s) and 1.32 s at 32 × 256 (24.2 windows/s); ~15 GB GPU memory. Two
  epochs over ~40,000 windows (with crops) ≈ 1.0–1.5 h, plus ~20 min to re-score all 92k
  windows (ModernBERT inference ran at 51–94 windows/s), then retrain the fusion (minutes).
- **Success means:** on held-out Grok-4.3, TPR ≥ 60 % at the 1 % threshold for windows of
  101–400 words in both registers and ≥ 40 % at 40–100 words, with measured human FPR ≤ 1 % / 5 %
  per length band in both registers; DetectRL-X Gemini-2.5-Flash and GPT-4o TPR @5 % ≥ 70 %; the
  thesis ≤ 5 % of windows at or above the 5 % threshold; and at least 4 of the 6 note passages at
  or above it (weak evidence: one document).
- **Risk:** over-fitting to the five training generators' style; the held-out Grok and
  DetectRL-X numbers are the check.


## 8. Fine-tuned ModernBERT (`2026.12.1`, staging only)

`2026.12.1` replaces the published ModernBERT checkpoint with our fine-tune of it. GPT-2 features
and TF-IDF are unchanged. It is validated (rescore max |dp| 2.4e-08) but **not published** to
`<SSD>/calibration/`, because the app cannot load local weights yet (8.5).

### 8.1 What was run

- **Data uploaded:** `split == "train"` windows only (public corpora and our own generations):
  17,878 fine-tuning windows plus a 1,500-window monitoring slice, 17 MB in total. The train
  split's document groups are divided by a hash of `group_id`: about 70 % `ft` (fine-tune) and
  30 % `fuse`. The fine-tune never sees `fuse`, and train.py fits the ModernBERT logistic map and
  the fusion **only on `fuse` rows** (7,769 windows). The fusion weights are therefore not fitted
  on memorised scores. Held-out generators and domains, calib, test, adversarial and the user's
  documents never left the Mac.
- **Training:** `pipeline/finetune.py` (plain PyTorch, also runs on MPS), launched by
  `pipeline/finetune_modal.py` on one Modal **L4**. Starting checkpoint
  `GeorgeDrayson/modernbert-ai-detection`; 2 epochs, batch 32, AdamW lr 2e-5, linear warm-up and
  decay, class-weighted cross-entropy, bf16 autocast, 512 tokens. Each window is replaced by a
  random 40–200-word crop with probability 0.5.
- **Measured cost:** timing test 0.69 s/step (46 windows/s, 12.6 GB peak). Full run 1,118 steps,
  780 s of training, 836 s wall. Modal metered **$0.21–0.22** for both runs, covered by the
  plan's free credits ($0.00 billed). The app, containers and volume were removed afterwards.
  Re-scoring 88,297 windows on the Mac (MPS fp16) ran at 45 windows/s, about 33 min.
- **Weights:** `<SSD>/models/modernbert-ft-20261205/` (598 MB safetensors, sha256 `82ccbfc2…0e49b26`).
  Monitoring AUROC 0.869 → 0.998. That slice is in-distribution, so this is not a held-out result.
- **Fusion:** `sigmoid(-5.60 + 0.68·gpt2 + 7.39·modernbert + 3.02·tfidf)`. Thresholds 0.946 (1 %)
  and 0.117 (5 %).

### 8.2 Main test sets, fused (2026.12.0 → 2026.12.1)

| Set | AUROC | TPR @1 % | FPR @1 % | TPR @5 % | FPR @5 % |
|---|---|---|---|---|---|
| In-domain academic | 0.982 → 0.996 | 79.4 → 93.1 % | 0.8 → 0.8 % | 91.8 → 98.6 % | 4.8 → 4.6 % |
| Academic + informal | 0.967 → 0.994 | 71.0 → 86.9 % | 0.7 → 0.8 % | 84.4 → 97.7 % | 4.6 → 4.7 % |
| Informal | 0.949 → 0.969 | 11.6 → 42.6 % | 0.0 → 0.6 % | 32.2 → 91.9 % | 1.7 → 6.0 % |
| Grok-4.3 academic (held out) | 0.943 → 0.997 | 50.6 → 93.7 % | | 73.8 → 99.3 % | |
| Grok-4.3 informal (held out, n = 55) | 0.967 → 0.996 | 38.2 → 83.6 % | | 65.5 → 100 % | |
| Unseen generators (all) | 0.953 → 0.995 | 50.5 → 85.8 % | 0.6 → 0.8 % | 72.5 → 98.5 % | 3.5 → 4.5 % |
| Unseen academic fields | 0.966 → 0.999 | 54.1 → 91.6 % | 0.1 → 0.0 % | 72.9 → 98.5 % | 0.9 → 0.2 % |
| Unseen domains (all) | 0.826 → 0.955 | 24.1 → 56.0 % | 0.7 → **2.0 %** | 43.8 → 90.5 % | 4.3 → **8.7 %** |
| Adversarial | 0.855 → 0.916 | 57.6 → 71.7 % | 1.4 → 1.3 % | 69.9 → 83.7 % | 7.0 → 7.8 % |

Calibration error (ECE) on informal text drops from 0.413 to 0.093.

**The cost is false positives on human text unlike the calibration humans.** At the 5 %
threshold: DetectRL-X webtext humans 33.0 → 57.3 %, SEO 21.9 → 34.6 %, news 0.2 → 11.0 %; MAGE
TL;DR 7.2 → 21.7 %, SQuAD 2.8 → 12.5 %; arXiv abstracts 12.1 → 18.3 %. Human academic paper and
thesis-abstract windows stay at 0–3 %. The fine-tuned model scores almost every in-distribution
human near 0, so the 5 % threshold falls to 0.117, and human text from other sources clears it
easily.

### 8.3 Length bands (`reports/bands_2026.12.1.md`)

`operating_points_by_length` is a new, additive field. Per band, the threshold is the stricter of
the per-register thresholds on that band's calib humans, but **never looser than the global
threshold**. Without that floor, the 301–400-word band's 5 % threshold fell to 0.014, and 41 %
of the thesis windows were flagged. Held-out Grok-4.3 TPR at the per-band 1 % threshold:

| Window words | 2026.12.0 | 2026.12.1 | Target | Test human FPR (2026.12.1) |
|---|---|---|---|---|
| 0–100 | 1.5 % | 29.9 % | ≥ 40 % | 0.4 % |
| 101–200 | 16.5 % | 72.9 % | ≥ 60 % | 1.1 % |
| 201–300 | 44.8 % | 94.0 % | ≥ 60 % | 0.5 % |
| 301–400 | 79.6 % | 93.9 % | ≥ 60 % | 0.0 % |

With the single global thresholds, short windows still over-flag humans: 0–100 words, 6.0 % at
the 1 % threshold and 25.7 % at the 5 % one. The per-band thresholds are what make short windows
usable.

### 8.4 Success criteria

| Criterion (from §7) | Result | |
|---|---|---|
| Grok-4.3, 101–400 words, TPR ≥ 60 % at the per-band 1 % threshold | 72.9 / 94.0 / 93.9 % | **met** |
| Grok-4.3, 40–100 words, TPR ≥ 40 % at the per-band 1 % threshold | 29.9 % (n = 67) | **missed** |
| DetectRL-X Gemini-2.5-Flash + GPT-4o, TPR at the 5 % threshold ≥ 70 % | 99.4 % (54.2 % before) | **met** |
| Thesis ≤ 5 % of windows at or above the 5 % threshold | 14.7 % (12.3 % before); likely AI 0.6 % (3.1 % before) | **missed** |
| ≥ 4 of 6 note passages at or above the 5 % threshold | 0 of 6; fused P(AI) 0.005–0.013 | **missed** |

The user's documents were scored on this Mac (`pipeline.diagnose`); no text left it. The thesis
windows are 291–400 words long, so the per-band and global thresholds coincide there. Its median
P(AI) fell from 0.116 to 0.011, but the tail sits above a 5 % threshold that is now very low
(0.117). The fine-tuned ModernBERT is *more* confident that the notes are human (median P(AI)
0.005, was 0.032). The notes are 48–238 words long, and none of the three detectors scores them
above 0.42.

A single "uncertain" threshold of about 0.9 would bring the thesis to 3.7 %, keep test human FPR
at 1.2 % and held-out Grok TPR at 96.6 %. That number was found by looking at the thesis, though,
so it is **not adopted**: it would be tuned on the evaluation document.

### 8.5 What the app needs before 2026.12.1 can be published

`detectors.modernbert.model` is now `"models/modernbert-ft-20261205"`, a path relative to the
data root (`MODELS_DIR`). The new field `model_sha256` signals that the weights are local.
`EncoderDetector` must load from `MODELS_DIR / model` when `model_sha256` is present, and mark
the detector unavailable if the folder is missing (never fall back to the Hub model). Optional:
pick the fused thresholds from `operating_points_by_length` by window word count; readers that
ignore the field use `operating_points` as today. Exact fields and an example are in the shared
notes (`data-engineer_modernbert-ft-loader-contract.md`).

### 8.6 What would close the remaining gaps (not run)

1. **Thresholds that hold on unfamiliar human text.** Choose the 5 % threshold on a calib pool
   that includes human text from outside the training domains: move part of the unseen-domain
   human documents (DetectRL-X news/webtext/SEO, MAGE SQuAD/XSum) from evaluation into calib, and
   keep the rest for testing. No GPU and no spend; a re-split and retrain take minutes.
2. **Short windows (0–100 words).** Recall at an honest 1 % FPR is the weak point (29.9 %, n = 67).
   More short training text from current generators would help, but that needs new generation
   (Poe spend), so it is left for the user to decide.
3. **The notes.** Every detector puts them firmly on the human side, which looks like a domain gap
   (short, structured personal notes) rather than a threshold problem. Closing it needs
   examples of that style from current models, which also means generation spend. It is not
   proposed without the user's go-ahead, and nothing from the notes may be used as training data.

### 8.7 Thresholds that hold on unfamiliar human text (`2026.12.2`)

`python -m pipeline.train --version 2026.12.2 --mb modernbert_ft --ood-calib` uses the same
models and fusion as 2026.12.1. Half of the unseen-domain human documents (by a hash of
`group_id`: 2,495 windows from 12 domains, including DetectRL-X news/webtext/SEO/wiki/novel,
MAGE SQuAD/XSum/HellaSwag and the held-out peS2o fields) move to `split = calib_ood` and form a
third threshold pool, "unfamiliar". Each threshold is the stricter of the academic, informal and
unfamiliar ones. The other half (2,593 windows) stays in evaluation, and Grok-4.3 stays entirely
held out. The user's thesis and notes were not used to choose anything; they were scored
afterwards as a pure test.

Thresholds: 0.967 (1 %) and 0.780 (5 %). In 2026.12.1 they were 0.946 and 0.117. The
unfamiliar pool sets both.

**Held-out unseen-domain humans** (the same 2,593 windows for every version; FPR at the 1 % / 5 % threshold):

| | 2026.12.0 | 2026.12.1 | 2026.12.2 |
|---|---|---|---|
| All | 1.0 / 4.5 % | 2.0 / 7.9 % | 1.2 / 4.7 % |
| DetectRL-X webtext | 8.3 / 32.1 % | 18.6 / 55.8 % | 12.2 / 39.1 % |
| DetectRL-X SEO | 5.3 / 24.3 % | 11.2 / 33.6 % | 6.6 / 21.7 % |

**Main sets, fused** (TPR / FPR at the 1 % and 5 % thresholds):

| Set | 2026.12.0 | 2026.12.2 |
|---|---|---|
| In-domain academic | 79.4 / 0.8 %, 91.8 / 4.8 % | 89.3 / 0.6 %, 96.9 / 1.7 % |
| Academic + informal | 71.0 / 0.7 %, 84.4 / 4.6 % | 81.6 / 0.6 %, 95.6 / 1.8 % |
| Informal | 11.6 / 0.0 %, 32.2 / 1.7 % | 27.1 / 0.2 %, 86.4 / 3.2 % |
| Grok-4.3 academic (held out) | 50.6 %, 73.8 % | 87.8 %, 98.5 % |
| Grok-4.3 informal (held out) | 38.2 %, 65.5 % | 70.9 %, 98.2 % |
| Adversarial | 57.6 / 1.4 %, 69.9 / 7.0 % | 66.8 / 0.9 %, 78.7 / 2.9 % |

Human FPR at the 5 % threshold, arXiv abstracts: 12.1 → 7.5 %; MAGE SciGen 15.9 → 6.2 %; TL;DR 7.2 → 13.3 %.

**Success criteria** (2026.12.2):

| Criterion | Result | |
|---|---|---|
| Grok-4.3, 101–400 words, TPR ≥ 60 % at the per-band 1 % threshold | 70.6 / 77.6 / 88.1 % | **met** |
| Grok-4.3, 40–100 words, TPR ≥ 40 % at the per-band 1 % threshold | 1.5 % (same as 2026.12.0); 61.2 % at the per-band 5 % threshold | **missed** |
| DetectRL-X Gemini-2.5-Flash + GPT-4o, TPR at the 5 % threshold ≥ 70 % | 98.4 % | **met** |
| Thesis ≤ 5 % of windows at or above the 5 % threshold (pure test) | 6.7 % with global thresholds (6.1 % per band); likely AI 0.6 % (2026.12.0: 12.3 % and 3.1 %) | **missed (narrowly)** |
| ≥ 4 of 6 note passages caught | 0 of 6 (max P(AI) 0.013) | **missed** |

Short windows: unfamiliar short human text needs a 0.992 threshold to stay at 1 %, which leaves
almost no recall at 0–100 words. The app currently applies only the global thresholds; for
windows of 100 words or fewer these give a human FPR of 4.4 % at the 1 % threshold and 12.4 %
at the 5 % one (2026.12.0: 2.8 % and 19.3 %).

**App check:** the Software Engineer's loader (PR #1, `6abd6d0`) parses 2026.12.2 as
calibrated, reports no missing detectors, and resolves the sha256-verified weights under
`MODELS_DIR`. It does not read `operating_points_by_length` (global thresholds only).

## 9. ModernBERT-only verdict (`2026.12.3`, published)

Asked for after the public benchmarks (docs/research-benchmarks.md §7) showed ModernBERT alone
beating the three-detector fusion. Built in `<SSD>/datasets/staging_calibration/2026.12.3/` and
published to `<SSD>/calibration/2026.12.3/` (§9.1).

```bash
python -m pipeline.broad_human     # extra human windows (ModernBERT scores were computed on the Mac)
python -m pipeline.train --version 2026.12.3 --mb modernbert_ft --ood-calib \
    --fusion-detectors modernbert --extra-human --no-cascade
python -m pipeline.evaluate --version 2026.12.3
```

**What changed.**
- The fusion is `{"detectors": ["modernbert"], "coef": [8.806], "intercept": -4.410}`. That is
  a monotone map of ModernBERT's probability. GPT-2 and TF-IDF keep their own calibrations
  (`detectors_outside_fusion`) so the app can still show them, but they no longer move the verdict.
- No TF-IDF cascade: a cheap screen would skip ModernBERT, the only detector that matters now.
- One-input map against ModernBERT + `heuristic_baseline`: on our held-out splits ModernBERT
  alone is as good or better (AUROC test 0.9965 vs 0.9949; unseen domain 0.9726 vs 0.9691;
  unseen generator 0.9963 vs 0.9955; adversarial 0.9088 vs 0.9084), so the heuristic is not used.
- **Broader human text for thresholds:** `pipeline.broad_human` takes DetectRL-X human documents
  that were never windowed (the build caps them at 300 per genre). They are split by the same
  group hash as calib_ood: 6,726 windows join threshold choice (pool `new_genres`), and 6,568
  are held out (split `test_x`). No benchmark uses these genres; the benchmark texts played no
  part in choosing thresholds.

**Thresholds** (stricter of four pools: academic, informal, unfamiliar, new genres): 1 % →
0.9872, 5 % → 0.9841, on the fused scale. The fused score tops out at 0.9878, so the
thresholds sit close together; at the logit level they are far apart.

**Held-out results** (`reports/eval_2026.12.3.md`; TPR / FPR at the 1 % and 5 % points, windows):

| Set | 2026.12.2 (fused) | 2026.12.3 (ModernBERT only) |
|---|---|---|
| In-domain academic | AUROC 0.9965; 89.3 / 0.6 %, 96.9 / 1.7 % | AUROC 0.9976; 72.5 / 0.0 %, 90.2 / 0.2 % |
| Unseen domain | AUROC 0.9553; 43.0 / 1.2 %, 85.1 / 4.7 % | AUROC 0.9735; 46.2 / 0.4 %, 75.7 / 1.9 % |
| Unseen generator | AUROC 0.9949; 78.0 / 0.5 %, 96.4 / 1.9 % | AUROC 0.9969; 70.2 / 0.0 %, 90.9 / 0.4 % |
| Adversarial | AUROC 0.9161; 66.8 / 0.9 %, 78.7 / 2.9 % | AUROC 0.9434; 51.8 / 0.0 %, 69.3 / 0.3 % |
| Informal | AUROC 0.9690; 27.1 / 0.2 %, 86.4 / 3.2 % | AUROC 0.9835; 43.3 / 0.0 %, 75.9 / 0.6 % |
| New genres, held out (human only) | unmeasured | FPR 0.8 % / 4.8 % (webtext 2.0 / 17.7 %, SEO 3.1 / 9.4 %) |

Held-out new-genre humans under looser rules: the 2026.12.2 rule (no new-genre pool) gives
2.7 % / 11.6 % (webtext 9.8 / 38.6 %), and pooling all calibration humans gives 1.8 % / 8.8 %
(`reports/bench_threshold_options_2026.12.3.md`). The thesis and the notes were not used or
scored for this version.

**App check** (backend on `main` at `f20b3ae`, with no backend edits):
- The loader parses 2026.12.3 as calibrated: fusion over `modernbert` only, no cascade, and no
  missing detectors.
- End to end (registry, ModernBERT on MPS, GPT-2 deliberately unavailable), the window score
  equals σ(b + c·p_ModernBERT), and the bands follow the new thresholds.
- 109 of 110 backend tests pass. `test_models_status_reports_tier_and_calibration` expects
  "uncalibrated", and it fails the same way with 2026.12.2 whenever any calibration is present.
- Things the app may want to change (not required):
  - GPT-2 and TF-IDF still load, run and appear as signals. They feed the confidence wording
    ("detectors disagree").
  - AI windows always get "low" confidence, because the fused maximum (0.9878) is within 0.12
    of the flag threshold. The same was true with 2026.12.2 (0.996 against 0.967).

### 9.1 Publication (2026-12-08)

The user approved publishing the strict thresholds above ("Publish it"), not either looser rule.
`calibration.json` and `classical_tfidf.joblib` were copied unchanged from staging to
`<SSD>/calibration/2026.12.3/`; `scores.parquet` stays in staging. 2026.12.0 and 2026.12.2 are
left in place as fallbacks. Checks after copying:

| Check | Result |
|---|---|
| `calibration.json` sha256, staged vs published | identical, `3a5695bc…2121` |
| `classical_tfidf.joblib` sha256, staged vs published | identical, `ec40312d…c8` |
| `created` newer than 2026.12.2 | 2026-12-08T04:45:49Z > 2026-12-05T19:56:37Z |
| `model_sha256` vs `models/modernbert-ft-20261205/model.safetensors` | match, `82ccbfc2…9b26` |
| Backend loader on `main` (`f20b3ae`), no `CALIBRATION_VERSION` set | sees 2026.12.0, 2026.12.2, 2026.12.3; selects **2026.12.3**, calibrated, fusion `modernbert`, thresholds 0.9872 / 0.9841, no missing detectors |

To roll back, set `CALIBRATION_VERSION=2026.12.2` (or move the 2026.12.3 folder out).

## 10. Academic scope (`2026.12.4`, published)

The user narrowed the tool to academic text: "I am not much worried about identifying texts
that are not academic. I think we should focus on academic ones (papers, thesis, articles,
etc.)". 2026.12.4 keeps 2026.12.3's weights and fusion map (checked identical: coef 8.806,
intercept −4.410) and re-chooses the thresholds on academic human text only. No model was run,
nothing was generated, and there was no Modal or Poe spend.

```bash
python -m pipeline.train --version 2026.12.4 --mb modernbert_ft --ood-calib \
    --fusion-detectors modernbert --extra-human --no-cascade --threshold-scope academic
python -m pipeline.bench.academic --old 2026.12.3 --new 2026.12.4   # saved scores only
```

### 10.1 Thresholds

- **Pools:** calib academic human windows, one pool per source: RAID abstracts (472), MAGE
  SciGen (1,018), pes2o papers (3,224) and theses.fr abstracts (816). The held-aside
  unseen-domain academic humans form the `unfamiliar` pool (pes2o fields, 1,360). Webtext, SEO,
  news, novel, wiki and informal text play no part. Benchmark texts play no part.
- **English only** (the user: "English only, please."): `pipeline/lang.py` screens each
  window by stopword shares. It found 51 theses.fr windows tagged `en` in the source that are
  French, plus 18 AI windows in other languages, 69 in all. They are left out of threshold
  choice (the theses pool goes from 816 to 802) and of the held-out checks. The thresholds came
  out identical, because RAID abstracts and SciGen set them. The 23 French human windows in the
  train split stay in the fine-tuned model's training data; a later fine-tune should drop them.
- **Result:** 1 % → **0.9855**, 5 % → **0.9566** (2026.12.3: 0.9872 / 0.9841). RAID abstracts
  set the 5 % cut and MAGE SciGen sets the 1 % cut. pes2o and theses humans score far lower.
- **Rejected first try:** pooling all academic humans into one pool gave 0.9641 / 0.0775. That
  held 1 % / 5 % on the pooled test set, but pes2o dominated the pool, and abstract-style text
  broke the promise. Held-out RAID abstract humans got 4.0 % / 18.5 % FPR, and the benchmark's
  RAID abstracts got 4.1 % / 18.4 %. Per-source pools fix this.
- **Held-out check (academic humans, never used for thresholds):**
  - all held-out academic humans: 0.1 % / 0.9 %
  - RAID abstracts: 0.6 % / 4.8 %
  - MAGE SciGen: 0.4 % / 3.1 %
  - pes2o: 0.0 % / 0.1 %
  - theses.fr: 0.0 % / 0.2 %

### 10.2 Academic subsets, old → new

From `reports/academic_2026.12.3_vs_2026.12.4.md`. Benchmarks use the independent view, per
text. AUROC is unchanged, because the score is the same.

| Set | AUROC | TPR @1 % | human FPR @1 % | TPR @5 % | human FPR @5 % |
|---|---|---|---|---|---|
| RAID abstracts (517 h / 20,694 AI) | 0.985 | 68.6 → 84.6 % | 0.0 → 0.6 % | 87.2 → 92.7 % | 1.0 → 4.8 % |
| DetectRL arXiv (7,522 h / 6,532 AI) | 0.953 | 40.0 → 61.8 % | 0.0 → 0.0 % | 66.6 → 77.4 % | 0.0 → 0.7 % |
| MAGE SciGen (not independent) | 0.992 | 52.6 → 79.0 % | 0.0 → 0.5 % | 84.3 → 94.4 % | 1.0 → 4.0 % |
| MAGE PubMedQA, GPT-4 OOD (200 h) | 0.771 | 16.3 → 31.8 % | 0.0 → 0.0 % | 34.0 → 43.5 % | 1.0 → 6.0 % |
| Ours: in-domain academic test (windows) | 0.998 | 72.5 → 87.8 % | 0.0 → 0.1 % | 90.2 → 95.3 % | 0.2 → 0.9 % |
| Ours: unseen academic domain | 1.000 | 75.0 → 90.8 % | 0.0 → 0.0 % | 93.0 → 96.4 % | 0.0 → 0.1 % |
| Ours: unseen generator (academic) | 0.998 | 75.3 → 91.1 % | 0.0 → 0.1 % | 93.0 → 96.2 % | 0.2 → 0.9 % |
| Ours: adversarial academic | 0.983 | 60.3 → 76.6 % | 0.0 → 0.1 % | 79.1 → 85.5 % | 0.2 → 0.9 % |

DetectRL AI rows carry no genre label. `pipeline.bench.detectrl_domain` recovers it from the
files' block layout and spot-checked it against the text. 9,413 rows stay unknown, mostly the
shuffled Varying_Length AI rows, and are left out of the arXiv subset.

### 10.3 Academic weak spots

**Better:** every AI-side slice catches more. Examples at the 1 % / 5 % points:
- DetectRL arXiv, LLM-polished AI: 52.7 / 82.4 → 77.8 / 90.1 %
- DetectRL arXiv, DIPPER-paraphrased: 55.8 / 80.6 → 78.1 / 89.2 %
- RAID abstracts, paraphrased: 48.3 / 79.5 → 75.2 / 88.4 %
- DetectRL arXiv, Claude-instant: 4.8 / 33.4 → 26.7 / 48.5 %

**Still weak, even after the gain:**
- Back-translated AI abstracts (DetectRL): 10.3 % / 26.5 %, AUROC 0.754.
- Decoder-paraphrased AI in our adversarial set: 11.2 % / 24.6 %, AUROC 0.861.
- GPT-3.5-paraphrased GPT-4 PubMedQA answers: 10.0 % / 20.5 %.
- Claude-instant: under 50 % at the 5 % point.

The threshold cannot fix these; the model needs to see such text (§10.5).

**Worse (human side):** more human text gets flagged.
- Human abstracts polished by an LLM (DetectRL): 0.9 / 10.5 → **6.2 / 25.4 %**.
- Human abstracts paraphrased by DIPPER: 0.0 / 3.2 → 0.8 / 15.5 %.
- RAID's paraphrased human abstracts: 0.7 / 14.1 → **9.7 / 28.9 %**.
- Back-translated and character-perturbed human abstracts stay at 0 %.
- Whether an LLM-polished human text *should* be flagged is a product decision (§10.5).

**Short passages (0–100 words):** more AI is caught (DetectRL arXiv 66.0 / 83.3 %, SciGen
62.1 / 90.6 %, ours 83.3 / 94.9 %), but the 5 % promise does not hold on short human text:
- SciGen: 13.4 % (321 humans)
- our test set: 10.5 % (124 humans)
- DetectRL arXiv: 6.6 % (182 humans)

At the 1 % point, short human text stays at 0.0–1.6 %. The backend applies one global
threshold. `operating_points_by_length` in the file has stricter short-band thresholds, but the
backend does not read them yet.

### 10.4 The price outside academic text

Human false-positive rate at the 1 % / 5 % points, 2026.12.3 → 2026.12.4 (held-out windows):

| Human text | 1 % point | 5 % point |
|---|---|---|
| Webtext (1,006) | 1.9 → **12.5 %** | 17.9 → **33.7 %** |
| SEO (1,002) | 3.0 → 7.6 % | 9.1 → 16.1 % |
| News (1,459) | 0.1 → 0.3 % | 1.0 → 4.5 % |
| Novel (1,886) | 0.1 → 0.6 % | 1.1 → 3.2 % |
| Wiki (1,215) | 0.1 → 0.1 % | 0.6 → 1.6 % |
| Informal (467) | 0.0 → 0.4 % | 0.6 → 1.9 % |
| Unseen-domain non-academic (1,209) | 0.8 → 3.6 % | 4.1 → 8.9 % |
| Benchmarks: MAGE DialogSum / HellaSwag / TL;DR | 0.6 / 0.2 / 0.3 → 8.6 / 2.0 / 1.9 % | 13.0 / 3.2 / 3.2 → 28.4 / 11.7 / 10.6 % |

The other benchmark human domains stay at or under 2.9 % at the 5 % point. If the app keeps
accepting any text, it should say that the rates apply to academic writing only. Otherwise a
web article or SEO page is flagged one time in three at the 5 % point.

**App check:** the backend on `main` (`8ff1ff6`), with no edits, loads the staged file from a
scratch copy and selects 2026.12.4 as calibrated. The fusion is `modernbert`, the thresholds are
0.9855 / 0.9566, and no detectors are missing. The file adds a top-level `"scope": "academic"`,
which the loader ignores.

### 10.5 Proposal: a second fine-tune for academic text (not run; needs the user's approval)

What the numbers above point to, in order of expected gain:

1. **Current generators writing academic sections, not just abstracts.** Introductions,
   related work, methods, results and discussion, conclusions, and thesis-chapter prose.
   Generators: GPT-5.4, Claude Sonnet/Haiku 5.5, Gemini 3.8 Flash, Llama 4 Maverick, DeepSeek-V3
   and Qwen. Keep Grok-4.3 held out. Claude-family text is the weakest generator now (Claude-instant
   48.5 % at the 5 % point). About 1,800 texts: 6 sections × 6 models × 50, half short
   (80–150 words) and half long (≈ 500 words).
2. **Paraphrased and back-translated AI academic text,** the two weakest AI slices. Take about
   1,000 of the new generations and transform each once: an LLM paraphrase, or a round trip
   through Portuguese or German (two calls). The final text is English; the
   other language is only an intermediate step. Scope is English academic text only (the user:
   "English only, please."); no multilingual data is proposed or costed. The theses.fr
   abstracts already in use are their English abstracts (`pipeline.extract.theses_fr` keeps
   `language == en`).
3. **AI-polished human academic paragraphs:** about 800, from public peS2o/arXiv train-split
   papers. This needs a labelling decision first:
   - Option A, label them AI: the tool then flags polished human text.
   - Option B, label them human: the tool learns to tolerate polishing, and the 25 % FPR in §10.3
     falls.

   DetectRL labels them human; our adversarial set labels `llm_polishing` as AI. I recommend B,
   with the rule that light language polishing is the author's own work. That matches how
   universities usually treat grammar tools, but the call is the user's.
4. **Human counterparts at no cost:** section-matched human paragraphs from peS2o full texts
   and arXiv (public, pre-2023), about 3 per AI text, so the model does not learn "methods
   section = AI". Short 40–100-word crops come from the existing crop augmentation, also free.

**Size:** about 3,600 new AI texts. With section-matched humans, that adds about 12,000
training windows to the 17,878 used before. The split rules are unchanged: new texts inherit
their paper's group split, and calib and test keep their share, so thresholds and held-out
checks stay honest.

**Cost estimate:**

| Item | Basis | Estimate |
|---|---|---|
| Poe, section generations (1,800) | 2026-12-04 batch: 207,952 points / 2,807 texts ≈ 74 per text | ≈ 135,000 points |
| Poe, paraphrase / back-translation (1,000 texts, ≈ 1.5 calls each) | input + output ≈ 2× a generation call | ≈ 110,000 points |
| Poe, polishing human paragraphs (800) | as above | ≈ 60,000 points |
| Poe, pilot and probes | 2026-12-04: ≈ 6,000 | ≈ 10,000 points |
| **Poe total** | | **≈ 315,000 points; suggest a 350,000 cap** |
| Modal, fine-tune on one L4 | 2026-12-05: 17,878 windows, 2 epochs, $0.22; ≈ 30,000 windows | ≈ $0.40 |
| Modal, re-scoring the calibration windows (≈ 130,000) on 4 L4 | 2026-12-08: 181,443 windows, $0.40 | ≈ $0.30 |
| Modal, re-scoring the three benchmarks (≈ 280,000 windows) | as above | ≈ $0.65 |
| Modal, timing test and margin | | ≈ $0.15 |
| **Modal total** | | **≈ $1.50; suggest a $3 cap** |

Models with long hidden reasoning (as Grok-4.3 had) can cost well over 74 points per text. The
cap is a hard stop, as in the first batch. What only the user can decide:
- the two spend caps;
- the label for polished human text (A or B);
- whether the app keeps accepting non-academic text, given §10.4.

### 10.6 Publication (2026-12-10)

The user approved publishing ("1. Agree", in reply to "Publish 2026.12.4? I recommend yes.").
`calibration.json` and `classical_tfidf.joblib` were copied unchanged from staging to
`<SSD>/calibration/2026.12.4/`. 2026.12.0, 2026.12.2 and 2026.12.3 stay in place as fallbacks.

| Check | Result |
|---|---|
| `calibration.json` sha256, staged vs published | identical, `bf070534…2e7c` |
| `classical_tfidf.joblib` sha256, staged vs published | identical, `ff35120c…572d` |
| `created` newer than 2026.12.3 | 2026-12-10T22:27:12Z > 2026-12-08T04:45:49Z |
| `model_sha256` vs `models/modernbert-ft-20261205/model.safetensors` | match, `82ccbfc2…9b26` |
| Backend loader on `main` (`8ff1ff6`), `CALIBRATION_VERSION` unset | sees 2026.12.0, .2, .3, .4; selects **2026.12.4**, calibrated, fusion `modernbert`, thresholds 0.9855 / 0.9566, no missing detectors |

To roll back, set `CALIBRATION_VERSION=2026.12.3`.

---

## 11. Second fine-tune for academic text (`2026.12.5`, staging only)

The user approved the run and its caps: 350,000 Poe points and $3 on Modal. They chose the
human label for lightly polished human text. They also asked for human text dated before LLM
writing tools, with a solid share from 2010 or earlier, and for English only. The weights and
the calibration are in staging only: `<SSD>/datasets/staging_models/modernbert-ft-20261210/`
and `<SSD>/datasets/staging_calibration/2026.12.5/`. Nothing was copied to `<SSD>/models/` or
`<SSD>/calibration/`.

### 11.1 Data added

**Dated human papers (`pes2o_x`).** 1,500 peS2o papers not yet in the corpus, `created` ≤
2021-12-31, ≥ 1,500 words, English, stratified by year: ≤ 2000: 250, 2001–10: 350, 2011–15:
350, 2016–21: 550. Up to 4 windows each. 7 papers overlapped an academic benchmark text and
were dropped (`pipeline.academic2 leakcheck`).

**Generations (`acad2`), Poe, 2026-12-10.** The sources were 110–300-word paragraphs from those
papers and from the dated theses.fr abstracts already in the corpus (title and abstract
skipped). Training generators: Claude Haiku 5.5, Gemini 3.8 Flash, GPT-5.4 mini,
Qwen3.8 Flash, Claude Sonnet 5.5 and GPT-5.4. Grok-4.3 is held out and writes only for
test-split or unseen-field papers. Each generated text joins its source paper's group, so it
lands in the same split.

| Kind | Label | Kept | What |
|---|---|---|---|
| polish | **human** (`llm_polish_light`) | 806 | grammar and fluency only; word overlap with the original median 0.93 (min 0.65); 0 dropped as too heavy (< 0.6) |
| rewrite | AI (`llm_rewrite`) | 410 | thorough rewrite of a human paragraph |
| paraphrase | AI (`llm_paraphrase`) | 508 | paraphrase of an existing AI text |
| back-translation | AI (`back_translation`) | 403 | English → Portuguese or German → English, two calls |
| section | AI | 467 + 120 Grok | section written from a title and outline, 80–550 words |
| original | human | 800 (516 already in the corpus as theses.fr) | the unedited source paragraphs |

2,715 calls; 2,714 kept, 1 dropped as non-English. 11 calls failed (`finish_reason=length`).
**Poe metered: 340,845 points** (860,445 → 519,600; internal stop at 340,000, hard cap
350,000). The pilot measured about 137 points per task, against 74 assumed, so the section
kind ran last and got 467 of the 1,395 planned.

**Training rules for this run.** These are new flags; the earlier calibrations are unchanged.
- Non-English train windows are dropped (39, including the French theses.fr windows).
- Human train windows dated 2022 or later are dropped: 664 peS2o windows from January to
  October 2022.
- Undated benchmark humans (RAID, MAGE, collected before 2022) are kept.

The fine-tune trained on 20,202 windows (previous run: 17,878).

**Year distribution, human academic windows (whole corpus after the rebuild):**

| Source | undated | ≤ 2000 | 2001–05 | 2006–10 | 2011–15 | 2016–19 | 2020–21 | 2022 |
|---|---|---|---|---|---|---|---|---|
| peS2o (first batch) | – | 192 | 208 | 576 | 2,876 | 5,004 | 5,340 | 1,804 |
| peS2o_x (new) | – | 996 | 320 | 1,072 | 1,400 | 1,092 | 1,092 | – |
| acad2 humans (polished + originals) | – | 148 | 63 | 221 | 287 | 222 | 148 | – |
| theses.fr | – | 360 | 227 | 585 | 938 | 787 | 353 | – |
| RAID / MAGE / DetectRL-X | 5,399 / 3,158 / 2,600 | – | – | – | – | – | – | – |

Sources without dates: RAID, MAGE and DetectRL-X human texts. In the fine-tune's training
humans, 2,130 windows are dated 2010 or earlier, 8,006 are dated 2011–21 and 1,891 are
undated (RAID, MAGE).

### 11.2 Model and thresholds

One L4 on Modal: 902 s, 1,264 steps, the same recipe as §8. Monitor AUROC went from 0.820
(base) to 0.9986. The fusion is ModernBERT-only: coef 8.995, intercept −4.440. The thresholds
are academic-scope, with the same rule as §10.1; the new pools are `academic:acad2` and
`academic:pes2o_x`.

| Point | 2026.12.4 | 2026.12.5 | Test TPR | Test specificity |
|---|---|---|---|---|
| 1 % | 0.98554 | 0.98848 | 87.8 % → 88.4 % | 99.89 % → 99.88 % |
| 5 % | 0.95660 | 0.97826 | 95.3 % → 95.1 % | 99.05 % → 99.47 % |

The 5 % point is still set by the RAID abstracts pool (4.87 % on calib).

### 11.3 Results (full tables: [`academic_2026.12.4_vs_2026.12.5.md`](../research/data/reports/academic_2026.12.4_vs_2026.12.5.md))

Benchmarks were re-scored with the new weights on the academic subsets only. Each side keeps
only the texts that are clean under its own leak index and scored on both sides.

**Better:**
- Our held-out academic sets, at the 1 % point:
  - thorough rewrites of human paragraphs: 37.5 % → 59.6 % TPR;
  - back-translated: 74.9 % → 87.1 %;
  - paraphrased AI: 85.6 % → 92.1 %;
  - generated sections: 82.0 % → 92.7 % (seen generators) and 88.2 % → 94.4 % (held-out
    Grok-4.3);
  - unseen academic domain: 88.9 % → 95.7 %.
- Lightly polished human paragraphs (ours, 242 windows): FPR 0.0 % → 0.4 % at 1 % and
  2.1 % → 1.7 % at 5 %. Both are within the promise.
- Human FPR on the benchmarks mostly falls, for example:
  - RAID abstracts: 0.6 → 0.4 % at the 1 % point and 4.8 → 4.1 % at the 5 % point;
  - MAGE SciGen: 4.0 → 2.5 % at 5 %.
- **Corrected 2026-12-12:** this list first said that the non-academic price falls too (webtext
  12.5 → 9.2 %). That was wrong. The extra human windows (DetectRL-X news, novel, SEO, webtext,
  wiki) still carried the 2026.12.4 model's scores, so that price is **unmeasured** for
  2026.12.5. Thresholds and academic results do not use those windows.

**Worse (independent benchmarks):**

| Set | 2026.12.4 → 2026.12.5 |
|---|---|
| DetectRL arXiv, all AI | AUROC 0.953 → 0.948; TPR @1 % 61.8 → 57.0 %; @5 % 77.4 → 73.4 % |
| RAID abstracts, all AI | AUROC 0.985 → 0.982; TPR @1 % 84.6 → 82.7 % |
| **Back-translated AI** (DetectRL arXiv) | AUROC 0.754 → 0.671; TPR @1 % 10.3 → 2.8 %; @5 % 26.5 → 15.6 % |
| **LLM-polished human** (DetectRL arXiv, 323) | FPR @1 % 6.2 → 14.6 %; @5 % 25.4 → 31.6 % |
| Paraphrased human, DIPPER (DetectRL) / LLM paraphrase (RAID) | @1 % 0.8 → 2.0 % / 9.7 → 10.8 %; @5 % 15.5 → 13.5 % / 28.9 → 29.6 % |
| Claude-instant (DetectRL arXiv) | AUROC 0.876 → 0.883; TPR @1 % 26.7 → 29.3 %; @5 % 48.5 → 46.5 % |
| Short passages, 0–100 words | DetectRL AUROC 0.931 → 0.905, TPR @5 % 83.3 → 75.7 %; RAID AUROC 0.991 → 0.979; ours: human FPR @1 % 0.8 → 1.6 % (@5 % 10.5 → 5.6 %) |
| MAGE SciGen / PubMedQA (not independent) | TPR @1 % 79.0 → 73.6 % / 75.5 → 66.0 % (clean GPT-4) |
| RAID paraphrased / synonym AI | TPR @1 % 75.2 → 70.1 % / 75.1 → 71.8 % |

**Reading.** The new data taught the model our generators' academic style and the attacks we
produced: in-distribution gains are large. The model did not generalise those gains to
independent benchmarks. Back-translated AI and LLM-polished human text, the two slices the
new data targeted, both got worse there. Labelling our light polish as human did not make
DetectRL's polished humans look human, and they now score higher. A likely reason is a style
gap: DetectRL's polish prompts differ from ours, and its back-translation uses older systems.
The higher 5 % threshold explains part of the TPR drop at that point, but not the AUROC drops.
**Recommendation: keep 2026.12.4 published and do not publish 2026.12.5.** Before any third run,
match the attacks to the benchmarks' own recipes (prompts and translation systems) and hold
one benchmark-style attack family out as the test.

### 11.4 Spend

| Item | Metered |
|---|---|
| Poe, all generations including the pilot | **340,845 points** (cap 350,000) |
| Modal, fine-tune (1 × L4, 902 s) | $0.22 |
| Modal, per-window features (GPT-2 on the 9,234 new windows; new model on all 97,531; old model on the new windows; two runs lost to bugs, fixed: CPU device, wrong copy path) | $0.60 |
| Modal, benchmark logits (academic subsets, 38,649 windows; one crash-loop at start-up before the fix) | $0.10 |
| **Modal total** | **$0.91** (cap $3; `modal billing report` at 2026-12-11 01:57 UTC) |

### 11.5 Re-run

```bash
python -m pipeline.academic2 humans && python -m pipeline.academic2 run --pay --cap 340000
python -m pipeline.academic2 extract && python -m pipeline.academic2 leakcheck
python -m pipeline.build                      # back up windows.parquet first
python -m pipeline.finetune export --dir finetune2
FT_TIMEOUT_MIN=30 modal run -m pipeline.finetune_modal --mode full --max-usd 0.7 --data-dir finetune2 \
    --dest-dir "<SSD>/datasets/staging_models"
modal run -m pipeline.features_modal --which gpt2 --only-missing --max-usd 0.25
modal run -m pipeline.features_modal --which modernbert_ft2 --model-dir <staged weights> --max-usd 0.9
AIDETECT_FT_MODEL=<staged weights> python -m pipeline.train --version 2026.12.5 \
    --mb modernbert_ft2 --english-train --ood-calib --fusion-detectors modernbert \
    --extra-human --no-cascade --threshold-scope academic
python -m pipeline.bench.leak build --out <SSD>/bench/leak_index_2026.12.5.npz
modal run -m pipeline.bench.modal_logits --benches detectrl,mage,raid_slice --gpus 2 \
    --max-usd 1.2 --windows-per-s 100 --scope <SSD>/bench/scope_academic.parquet \
    --cal 2026.12.5 --cal-dir <staged calibration> --model-dir <staged weights> --out /window_logits_ft2
python -m pipeline.bench.rescore --calibration-dir <staged calibration> \
    --leak-index <SSD>/bench/leak_index_2026.12.5.npz --logits-dir <SSD>/bench/window_logits_ft2 \
    --run-id offline-2026.12.5
python -m pipeline.bench.academic --old 2026.12.4 --new 2026.12.5 \
    --bench-run offline-2026.12.3 --bench-run-new offline-2026.12.5
```

---

## 12. Plan: a larger base model (ModernBERT-large; not run, needs a spend cap)

Step one of the user's roadmap. 2026.12.4 stays live and is the model to beat. English academic
text only; weights and calibration go to staging.

### 12.1 Starting weights

The live model did not start from a plain language model. Its starting checkpoint was already an
AI detector (`GeorgeDrayson/modernbert-ai-detection`, trained on MAGE). Drayson published no
large version. Candidates read on the Hub on 2026-12-12:

| Checkpoint | Licence | Trained on | Verdict |
|---|---|---|---|
| **`ShantanuT01/vanguard-ai-text-detector`** (`823061be`) | MIT | ≈ 1.1 M texts: DACTYL 2.0, LLMTrace, MAGA-Bench. Second place at PAN-CLEF 2026 | **Pick** |
| `answerdotai/ModernBERT-large` (`45bb4654`) | Apache-2.0 | plain language model | Control, if the budget allows |
| `Coldstack/coldvoice-check-large-v1.1` | Apache-2.0 | training data not described; days old | No |
| `DrRiceIO7/Slop-Detector-v1`, `mild-rgb/eli5-human-vs-ai-detector` | Apache-2.0 | 4,579 "slop" scores; ELI5 answers only, blind to older models by its own card | No |
| `desklib/ai-text-detector-v1.01` | MIT | RAID, DeBERTa-v3-large | No: other architecture, and RAID would stop being a test |

Why Vanguard: its authors excluded DetectRL from training and report AUROC 0.937 on it, and
neither RAID nor MAGE is named as a training set. Its data includes academic text (LLMTrace paper
abstracts, MAGA-Bench S2ORC).

Risks:
- **The comparison is not size alone.** Size and earlier detector training both change. Only the
  plain-large control separates them, and not fully, since the live model had a MAGE stage that
  plain large lacks.
- **Some of its human training texts are in our benchmarks** (checked 2026-12-12, section 12.6).
  They must be left out of every comparison.
- It has one sigmoid output. `finetune.two_class_head` turns that into the two-class head the app
  expects, with identical scores (tested).

### 12.2 Data and recipe

**Data: the first set** (`datasets/finetune`, 17,878 windows, behind the live model). The second
set made the base model worse on the independent benchmarks, so using it would hide what size does.
Calibrate on the live model's own window table (`--windows-file windows_2026.12.4.parquet`).

| Setting | Live model | Large | Why |
|---|---|---|---|
| Learning rate | 2e-5 | 1e-5 | larger, already-trained detector; less forgetting |
| Batch | 32 | 32, as 4 micro-batches of 8 | batch 32 peaked at 12.6 GB for base; large would need ≈ 33 GB (estimate) and an L4 has 24 |
| Warm-up | 6 % | 10 % | gentler start |
| Epochs, crops, 512 tokens, class weights | 2, 0.5, … | same | one change at a time |

### 12.3 Cost

Basis: metered base-model jobs × 3.1 (large needs 3.0 × the arithmetic per token; the Mac measured
2.5 ×). The timing run replaces this estimate before the full run starts.

| Job | Expected | Worst case the guard allows |
|---|---|---|
| Timing run, 60 steps | $0.07 | $0.30 |
| Fine-tune, 1,118 steps, ≈ 45 min on an L4 | $0.60 | $1.32 |
| Score 110,825 windows for the calibration (13,294 extra human windows included) | $0.67 | $2.88 |
| Academic benchmark subsets, 38,740 windows | $0.27 | $1.75 |
| **Total, academic scoring** | **≈ $1.60** | jobs run one at a time |
| Full benchmarks instead (≈ 230,000 windows) | + $1.30 | $5.27 for that job |
| Plain-large control (fine-tune, calibration, academic scoring) | + $1.55 | |

A job starts only if metered spend + its worst case fits the cap. That needs about $3.55 before the
calibration scoring, so the caps below are higher than the expected spend:

- **$4: Vanguard start, academic scoring (recommended).** No Poe points.
- $6: the same plus the plain-large control.
- $7: Vanguard start with full benchmark scoring.

### 12.4 Speed and memory on the user's Mac

Measured on the M3 Max with `python -m pipeline.local_speed` (128 windows of 512 tokens, fp16 on
MPS, batch 8 as in the app; CPU: 16 windows). Random weights, since speed depends on the
architecture only; repeat once with the real weights (`--model-dir`) before any publication.

| | Base (live) | Large | Ratio |
|---|---|---|---|
| MPS, per window | 23.5 ms | 58.2 ms | 2.5 × |
| CPU, per window | 72 ms | 189 ms | 2.6 × |
| Peak process memory, MPS / CPU | 1.3 / 1.8 GB | 1.8 / 3.1 GB | |
| Weights on disk, fp32 | 0.6 GB | 1.6 GB | 2.6 × |
| 60,000-word thesis (≈ 172 windows), model time only | ≈ 4 s | ≈ 10 s | |

An 8 GB laptop and a Mac without this GPU are **unmeasured**.

### 12.5 What counts as better

Fixed before the run. On the independent academic subsets (RAID abstracts, DetectRL arXiv),
against 2026.12.4 (AUROC 0.985 and 0.953; TPR at 1 % 84.6 % and 61.8 %):

1. AUROC and TPR at the 1 % point are no lower on either set, and higher on at least one.
2. LLM-polished human text is flagged no more often than now (6.2 % at 1 %).
3. Human FPR stays within the promise (1 % / 5 %) on clean academic text.

If any of these fails, 2026.12.4 stays live. Publishing is the user's decision either way.

### 12.6 Overlap check of the pick (2026-12-12, before any training)

`pipeline.bench.pretrain_overlap` compared the public training sets named for Vanguard (DACTYL,
LLMTrace English, MAGA; all splits) with our unattacked benchmark texts and our human
calibration windows. It ran in Modal CPU containers, $0.03 metered.

| Set | Human texts also in the training sets | AI texts |
|---|---|---|
| RAID abstracts (decides) | 84 of 517 (16 %) | 0 of 20,694 |
| DetectRL arXiv (decides) | 75 of 2,555 unique (3 %) | 0 of 6,532 |
| MAGE SciGen (not independent anyway) | 151 of 2,524 | 56 of 2,239 |
| MAGE PubMedQA | 0 of 200 | 0 of 600 |
| Our academic human windows: calibration | 127 of 5,530 (2.3 %) | not checked |
| Our academic human windows: test | 144 of 6,437 (2.2 %) | not checked |

The RAID and DetectRL matches are human abstracts labelled human in those sets. A model that has
seen them would give them low scores, which flatters its false-alarm rate and AUROC.

Leaving those texts out barely moves the live model, so the test stays usable. 2026.12.4 on the
reduced sets: RAID abstracts AUROC 0.985, TPR at 1 % 84.6 %, human FPR 0.5 % (433 humans);
DetectRL arXiv 0.953, 61.8 %, 0.0 % (7,296 human rows).

Limits: DACTYL 2.0 is not public and the exact subsets used are not stated, so a text we did not
find may still have been used. The check finds copies, not rewritten versions, and it did not look
at attacked benchmark texts.

### 12.7 Two runs on reduced sets (rules fixed before any training)

- Every matched text (`manifests/pretrain_overlap_excluded.csv`, hashes only) is left out of the
  benchmarks, the calibration windows and the fine-tune set, for both large models and for the
  2026.12.4 baseline. Fine-tune set: 17,680 windows (was 17,878). Window table: 87,447 (was 88,297).
- Vanguard start and plain ModernBERT-large start get the same data and recipe.
- The success rule is the one in 12.5, read on the reduced sets.
- **Narrow win = unproven.** A gain over 2026.12.4 counts only if the paired bootstrap 95 %
  interval of the difference excludes zero, and it is at least 0.005 AUROC or 3 points of TPR at
  the 1 % point. Because of possible unseen overlap, a Vanguard gain that the control does not
  share in direction is reported as unproven too.
- 2026.12.4 is judged with its published thresholds. The same weights recalibrated on the reduced
  windows (`2026.12.4-reduced`) are shown beside it.

### 12.8 Result (2026-12-12): neither large model replaces 2026.12.4

Fine-tunes: 1,106 steps, ≈ 1,750 s each on an L4, 17.9 GB peak (micro-batches of 16). Staged
calibrations `2026.12.6-vanguard` and `2026.12.6-plain`. Full tables:
`research/data/reports/large_vs_2026.12.4.md`. Metered Modal cost $1.73 of the $7 cap.

| Success rule (12.5), reduced sets | 2026.12.4 | Vanguard start | Plain-large control |
|---|---|---|---|
| 1. RAID abstracts AUROC / TPR at 1 % | 0.985 / 84.6 % | 0.989 (narrow, unproven) / **90.0 %** | 0.981 / 83.8 % (both worse) |
| 1. DetectRL arXiv AUROC / TPR at 1 % | 0.953 / 61.8 % | **0.988 / 89.4 %** | 0.947 (worse) / 68.5 % |
| 2. Polished human text flagged at 1 % (max 6.2 %) | 6.2 % | **43.3 %** | 16.7 % |
| 3. Clean human FPR at 1 %: RAID / DetectRL | 0.5 / 0.0 % | 1.2 / 0.4 % | 0.2 / 0.2 % |
| 3. Clean human FPR at 5 %: RAID / DetectRL | 4.8 / 0.7 % | 4.4 / 2.4 % | 4.6 / 2.5 % |
| Verdict | stays live | fails rule 2, and rule 3 by a hair | fails rules 1 and 2 |

- **Vanguard finds far more AI text but also flags human authors who polished with an LLM.** On
  DetectRL arXiv that is 140 of 323 texts, against 20 today. The RAID miss on rule 3 is 5 of 433
  texts, too few to tell 1.2 % from 1 %.
- **A stricter threshold does not rescue it** (checked after the fact, not part of the rule). With
  each threshold raised until polished human text is flagged no more than today, TPR is 62.2 % on
  RAID and 60.2 % on DetectRL for Vanguard, against 84.2 % and 61.0 % for the live model. For the
  control it is 70.5 % and 56.4 %.
- **Size alone did not help.** The control is worse on AUROC on both sets. The gain comes with
  Vanguard's earlier detector training, not from the larger model. The control has no MAGE stage,
  unlike the live model, so this is not a pure size test.
- **The control does not share the direction of Vanguard's gains on three of the four numbers in
  rule 1**, so by the rule in 12.7 those are unproven. Unseen overlap could explain part of them:
  DACTYL 2.0 is not public, the check finds copies only, and attacked texts were not checked.
- **Also worse for Vanguard:** MAGE SciGen (AUROC 0.992 → 0.979, TPR 79.0 → 72.9 %), paraphrased
  RAID human text (9.7 → 15.9 % flagged), non-academic humans (3.6 → 6.7 %; out of scope).
- **Also better for Vanguard:** GPT-4 in RAID (TPR 75.6 → 92.0 %), Claude-instant in DetectRL
  (26.7 → 88.5 %), character and word perturbation (40.2 → 94.0 %), back-translated AI text
  (10.3 → 38.5 %).
- Full benchmark scoring was skipped for both: Vanguard because of its MAGE overlap, the control
  because it is not the better model.
- Our own AI windows were not checked for overlap. The live model was itself fine-tuned on the
  198 windows left out here; only its evaluation uses the reduced sets. The extra non-academic
  human windows (`drlx`) were not scored.

## 13. Robustness training on the base-size model (roadmap step 4)

Goal: generalise better than 2026.12.4 to the independent benchmarks without accusing more
humans. Cap: what is left of the user's $7 for large-model work, "use the remaining $5.27 for
step 4". Modal's bill for that earlier work has since settled at $1.744, so the runs here are
held to **$5.25**. No Poe points.

### 13.1 Rules, fixed before any variant was scored (2026-12-12)

**Data for choosing and data for the verdict.** `pipeline.bench.holdout` splits RAID abstracts
and DetectRL arXiv (reduced sets, section 12.7) in half by source text, so an abstract and its
paraphrase are always on the same side. RAID gives a source id; DetectRL does not, so its texts are
linked by TF-IDF similarity. Polished human texts are split pair by pair on the live model's score,
so both halves are about equally hard for it.

| Part | RAID clean humans / AI rows | DetectRL clean humans / AI rows | Polished human rows |
|---|---|---|---|
| choose | 224 / 10,606 | 3,640 / 3,384 | 160 |
| final | 209 / 10,088 | 3,656 / 3,148 | 163 |

MAGE SciGen is reported only: the starting checkpoint was trained on MAGE.

**Choosing.** Every variant is calibrated as 2026.12.4 was (thresholds from our own human
calibration windows; no benchmark text) and scored on the *choose* half only. A variant is
eligible if, on that half, it flags at most 6.2 % of polished human text at the 1 % point, and
clean humans stay within 1 % and 5 % or the live model's own rate on that half, whichever is higher
(live reads 5.4 % at the 5 % point on RAID there). Among eligible variants the highest mean of the
two TPRs at the 1 % point wins. If none is eligible, the one with the highest mean TPR after its
threshold is raised to flag no more polished human text than the live model is reported as the best
attempt, and nothing is proposed for publishing.

**Verdict.** The chosen variant alone is scored on the *final* half, once, against 2026.12.4:

1. AUROC and TPR at the 1 % point no lower on RAID abstracts or DetectRL arXiv, and at least one of
   the four better by the test of section 12.7 (95 % interval excludes zero, and ≥ 0.005 AUROC or
   ≥ 3 points).
2. **Hard limit:** LLM-polished human text flagged at the 1 % point ≤ 6.2 %, on the final half and
   on both halves together. The live model reads 6.7 % (11 of 163) on the final half, so this is
   slightly stricter than "no worse than today".
3. Clean human text within 1 % and 5 % on both sets.

The number of variants tried is reported. The benchmarks are not untouched: 2026.12.5 and the large
models were judged on all of these texts, and that is why this step exists.

### 13.2 What is tried

1. **Weight mixing, no training.** S = `GeorgeDrayson/modernbert-ai-detection`, A = 2026.12.4's
   fine-tune, B = 2026.12.5's. Mixes of S and A, S and B, A and B, and all three.
2. **Training variants**, picked after step 1 by what it shows: pull toward the starting weights
   (`--anchor`), smaller learning rates for lower layers (`--llrd`), frozen lower layers
   (`--freeze-layers`), averaging of the weights along the run (`--avg-from`).
   Added after step 1, before any training: light random typos and word edits on texts of both
   classes (`--noise-p`), because edited AI text is the live model's largest generic gap.

### 13.3 Result (2026-12-12): no variant replaces 2026.12.4

Six training runs; 31 new checkpoints and mixes (plus S, A and B as references) were compared on
the *choose* half. The fixed rule picked `noise30_anchor100_avg_S25`: trained with typos and word
edits on 30 % of texts and a pull toward the start (strength 100), weights averaged over the second
half of the run, then mixed 75/25 with the starting weights. Only that one was scored on the
*final* half. Metered cost: **$3.27** of $5.25. Tables: `reports/robust_choose.md` (choosing),
`reports/robust_vs_2026.12.4.md` (verdict).

| Rule (13.1), final half | 2026.12.4 | Chosen variant | |
|---|---|---|---|
| 1. RAID AUROC / TPR at 1 % | 0.985 / 84.3 % | 0.983 / 83.8 % | both worse |
| 1. DetectRL AUROC / TPR at 1 % | 0.959 / 65.0 % | 0.958 / 66.7 % | TPR gain too small to count |
| 2. Polished human flagged at 1 % (max 6.2 %) | 6.7 % | 6.7 % (both halves: 5.6 %) | over the limit, same as live |
| 3. Clean human at 1 %, RAID / DetectRL | 0.5 / 0.0 % | 0.0 / 0.1 % | within |
| 3. Clean human at 5 %, RAID / DetectRL | 4.3 / 0.8 % | 3.8 / 2.2 % | within |
| Verdict | stays live | **fails rules 1 and 2** | |

The live model would also miss rule 2 on this half; the failure that matters is rule 1. On the
*choose* half the same variant looked 5.6 points better on DetectRL TPR. On new texts 1.7 points
were left.

Final half, TPR or flag rate at the 1 % point:

| | 2026.12.4 | Chosen variant |
|---|---|---|
| **Better:** AI text with character or word edits | 43.9 % | 59.7 % |
| **Better:** ChatGPT / Llama-2 in DetectRL | 73.6 / 81.9 % | 83.3 / 87.2 % |
| **Better:** MAGE SciGen (start was trained on MAGE) | 79.0 % | 84.7 % |
| **Same:** back-translated AI text | 12.9 % | 13.2 % |
| **Same:** paraphrased human text, RAID / DetectRL | 8.3 / 0.8 % | 9.0 / 0.8 % |
| **Worse:** our academic text from unseen fields | 90.8 % | 80.6 % |
| **Worse:** Claude-instant | 32.5 % | 27.3 % |
| **Worse:** passages up to 100 words, DetectRL / RAID | 70.0 / 84.4 % | 63.5 / 83.9 % |
| **Worse:** unedited AI text, DetectRL | 86.9 % | 82.8 % |
| **Worse:** DIPPER-paraphrased AI text | 79.4 % | 74.0 % |
| **Worse:** non-academic humans flagged (out of scope) | 3.6 % | 5.9 % |

What the choosing half showed (not a verdict, one seed unless stated):

- **Mixing in starting weights lowers polished-human flags but costs RAID AUROC.** A with 25 % of S:
  5.6 → 3.8 % flagged, TPR about the same, RAID AUROC 0.985 → 0.983. No mix beat the live model on
  every number.
- **Noise raises recall on edited text but flags more polished humans** (5.6 → 8.1–13.8 %). Two seeds
  of the same recipe gave 11.2 % and 8.1 %, so differences of about 3 points here are noise.
- **Pulling toward the start, and lower rates for lower layers, did not help** on their own. The second
  was clearly worse (RAID TPR 85 → 68 %).
- Mixes with 2026.12.5's weights were no better than mixes with 2026.12.4's.

Limits: each half has about 160 polished human texts, so 6.2 % is 10 texts. DetectRL sources were
linked by similarity, so a few related texts may sit in different halves. The thresholds rest on
383 RAID calibration abstracts. The final half has now been used once; the next step needs new
test texts, or it must count this as a second look.

Weights: `datasets/staging_models/modernbert-ft-robust-20261212` (staging only, no calibration
folder; its thresholds are in the verdict JSON). The other runs were deleted; their settings are
in `<SSD>/bench/robust/train_logs/`.

## 14. Plan: benchmark-style training data (roadmap step 1; not run, needs spend approval)

Written 2026-12-19. Nothing here was run on Modal or bought on Poe. It uses the benchmarks' public
code, files already on the SSD and free price lists.

**Asked for:** up to **$1.50 of Modal** for stage 1, then up to **300,000 Poe points and $8.00 of
Modal** for stages 2 and 3, only if stage 1 says go.

### 14.1 What went wrong in 2026.12.5

Word similarity between a text and its edited version (1 = unchanged; word-sequence match):

| Edited text | Label | Median | Middle half |
|---|---|---|---|
| DetectRL polished human (244 arXiv texts matched to their original) | **human** | 0.57 | 0.48–0.65 |
| DetectRL back-translated human (243 matched) | human | 0.49 | 0.44–0.53 |
| DetectRL DIPPER human (249 matched) | human | 0.59 | 0.52–0.65 |
| Our 2026.12.5 polish (806) | human | 0.96 | 0.93–0.98 |
| Our 2026.12.5 rewrite of human text (410) | **AI** | 0.45 | 0.34–0.53 |
| Our 2026.12.5 back-translation (403) | AI | 0.87 | 0.83–0.90 |

- Our polish barely changed the text, so it taught nothing about DetectRL's polish.
- Human text rewritten by an LLM was labelled AI, at an edit strength that overlaps what DetectRL
  labels human. This probably caused the rise in flagged polished humans (6.2 → 14.6 %). It is not
  proven; stage 1 tests it.
- Our back-translation used strong LLMs and came back nearly unchanged. DetectRL's came back from
  Google Translate with translation errors.

### 14.2 How the benchmarks make these texts

Sources: DetectRL ([paper](https://arxiv.org/abs/2410.23746),
[code](https://github.com/NLP2CT/DetectRL) at `3472f0a`, `Data_Generation/`) and RAID
([paper](https://arxiv.org/abs/2405.07940), [code](https://github.com/liamdugan/raid) at `411875b`,
`generation/adversarial/`). Settings below were read in the code unless marked "paper".

| Kind | How it was made | Can we make it? |
|---|---|---|
| LLM polish (DetectRL only) | One prompt: polish to "academic abstract style" with the same number of sentences, improving spelling, grammar, clarity, concision and readability. Applied to human and AI text. The polisher is the model that wrote the paired AI text: GPT-3.5-turbo, Llama-2-70b-chat, Claude-instant-1.2 or PaLM-2, 700 sources each | **Prompt: yes.** Models: not on Poe's list today. Llama-2-70b has open weights behind a licence form; the other three are closed. Current models stand in |
| Back-translation (DetectRL only) | Google Translate web page, English → Chinese → English | **Close, not exact.** Poe lists no translator, and we will not scrape the page. Open translators MADLAD-400-3B and OPUS-MT on Modal, same pivot |
| Paraphrase, RAID | DIPPER 11B, lexical 60, order 0, 3 sentences at a time, sampling with top-p 0.75, earlier output as context | **Yes**, on Modal (Apache-2.0 weights) |
| Paraphrase, DetectRL | Same model, lexical 40, order 40, greedy, first sentence used only as context and dropped from the output | **Yes**, on Modal |
| Character / word edits | DetectRL: TextAttack's DeepWordBug, TextFooler, TextBugger. RAID: 11 attacks, e.g. synonyms 50 %, misspelling 20 % | **Yes**, CPU |
| Mixed text (DetectRL) | A quarter of the sentences swapped. AI text with human sentences stays AI; human text with AI sentences stays human. Another kind shuffles sentences from four LLMs (AI) | **Yes**, free |
| Prompt attacks (DetectRL) | Three similar abstracts as examples; or "describe how humans write, then write like that" | Yes, on Poe. Left for roadmap step 2 |
| Plain AI abstracts | From the title only. RAID: 11 models, greedy and sampled, with and without repetition penalty (paper) | Prompt yes. RAID's older open models are left for step 2 |

RAID has no LLM polish and no back-translation.

### 14.3 Data plan

**Rule 1: the label says who wrote the content, not who edited it.** Human text stays human after
polish, paraphrase, translation or typos. AI text stays AI after the same edits.

**Rule 2: every edit is applied to a human text and an AI text from the same paper**, by the same
tool. The edit itself then says nothing about the label. 2026.12.5 broke this rule.

**Where the line is.** "Polish" prompts give human at any similarity ≥ 0.4. Below 0.4, or when the
prompt asks for a rewrite in the model's own words, the text is **left out of training**, not
labelled AI. The 410 rewrites from 2026.12.5 are dropped. The price: the detector will not be taught
to catch human text fully rewritten by an LLM. **This is a product choice for the user to confirm.**

Human sources: unused dated peS2o papers (created ≤ 2021-12-31), already on the SSD: 40,024 in the
train split, 22,475 calibration, 26,836 test. No download to the Mac.

| Training data (train-split papers) | Human | AI | Made with |
|---|---|---|---|
| Originals: paper abstract / AI abstract from its title | 1,000 | 1,000 | Poe |
| Polish: DetectRL's prompt for half, three reworded versions for the rest | 1,000 | 1,000 | Poe |
| DIPPER, half at RAID's and half at DetectRL's settings | 500 | 500 | Modal |
| Back-translation through Chinese, two translators | 500 | 500 | Modal |
| Character / word edits | 300 | 300 | Modal CPU |
| AI text with a quarter human sentences | – | 400 | free |
| **Total: 7,000** | **3,300** | **3,700** | |

Another 400 polished human texts from calibration-split papers help set the threshold.

Training generators, equal shares: gpt-4o-mini, llama-3.3-70b, mistral-7b-v0.3, claude-haiku-5.5,
gemini-3.8-flash, gpt-5.4-mini. qwen3.8-flash is dropped (it spent thousands of hidden tokens per
text). Never trained on: grok-4.3 and deepseek-v4-flash, which write the new test set.

Kept out of training: all RAID, DetectRL and MAGE test texts, **all of DetectRL's training files
too**, and the overlap texts in `manifests/pretrain_overlap_excluded.csv`. The near-duplicate check
of section 11 runs against all of them before training.

### 14.4 An untouched test set

**A. DetectRL's unused part.** `arxiv_2800.json` holds 2,800 arXiv abstracts with every edited
version. Only 252 of the polished human versions were in the test files we scored, so about **2,548
have never been scored or trained on**. Sources are split by id: 1,000 for choosing, 1,800 for one
final scoring. Every text already scored is removed by hash, leaving about 910 and 1,640 polished
humans. Most of the *unedited* human originals (2,558 of 2,800) were scored before, so clean-human
rates come from set B.

**B. Our own set, from test-split papers**, made with the methods above by the two held-out
generators: 1,000 human originals, 1,000 polished humans, 600 AI abstracts, 400 polished AI; DIPPER
and back-translation on 300 human and 300 AI each. Scored once, at the end. It shows whether a gain
holds for current models and not only for DetectRL's 2023 models.

RAID has no unused labelled abstracts on our test side, so it is only a check for losses.

**How many polished humans make the 6.2 % limit meaningful?** Chance of passing "at most 6.2 %
flagged", by the model's true rate:

| Texts | 95 % interval at 6.2 % | True 5 % | True 6.2 % | True 8 % | True 10 % |
|---|---|---|---|---|---|
| 160 (step 4) | 2.6–10.4 % | 72 % | 46 % | **17 %** | 4 % |
| 500 | 4.3–8.7 % | 91 % | 55 % | 8 % | 0.2 % |
| 1,000 (set B) | 4.8–7.9 % | 96 % | 53 % | 2 % | 0 % |
| 1,640 (set A, final) | 5.0–7.4 % | 98 % | 50 % | 0.3 % | 0 % |

**At least 1,000 are needed.** A model exactly at the limit is always a coin toss, so variants must
show 5 % or less while choosing.

**Success rule, fixed now.** At most six variants, chosen on set A's choosing part and RAID's
*choose* half. Eligible: polished humans ≤ 5.0 % at the 1 % point. The highest mean recall on edited
AI text wins. That one model is scored once on final A and on B, against 2026.12.4. It may be
proposed for publishing only if **all** hold:

1. Polished humans flagged at the 1 % point: ≤ 6.2 % on A **and** on B, separately. The limit does
   not move if the live model turns out to exceed it.
2. Recall at the 1 % point on edited AI text (mean of polish, DIPPER, back-translation, character and
   word edits): at least 5 points better on A, 95 % paired interval above zero, and not lower on B.
3. Nothing important lost: unedited AI text on A, RAID AUROC and TPR, and our unseen fields each
   within 3 points (AUROC within 0.005) of the live model.
4. Clean humans: ≤ 1 % and ≤ 5 % at the two points on B and RAID, or the live model's own rate if
   higher.

### 14.5 Stages and cost

Poe points per text come from token use in 2026.12.5, scaled to the 340,845 points metered then.
Models not used before are priced from Poe's public list. Modal rates: L4 $1.06/h (measured,
container included), A100-40GB about $2.50/h (list price plus CPU and memory). DIPPER's speed is an
assumption (1–2 s per text) until the pilot.

| Stage and job | Poe expected | Poe worst | Modal expected | Modal worst |
|---|---|---|---|---|
| **1. Is the diagnosis right?** Live model on A's choosing part; 2026.12.5's data retrained without the rewrites, two seeds | 0 | 0 | $0.90 | $1.50 |
| **2. Pilot**, 5 % of each job below (included in stage 3's figures) | – | – | – | – |
| **3a. Test set B** (2,000 texts) | 127,000 | 178,000 | – | – |
| **3b. Training and calibration texts** (3,400 texts) | 119,000 | 167,000 | – | – |
| 3c. DIPPER, 1,600 texts, A100 | – | – | $2.50 | $5.00 |
| 3d. Back-translation, 1,600 texts, L4 | – | – | $0.50 | $1.10 |
| 3e. Character / word edits and near-duplicate check, CPU | – | – | $0.15 | $0.40 |
| 3f. Four to six training runs, L4 | – | – | $1.50 | $2.40 |
| 3g. Scoring for choosing, then the final once | – | – | $0.90 | $1.50 |
| **Total** | **246,000** | **345,000** | **$6.45** | **$11.90** |

| Recommended cap | Poe points | Modal |
|---|---|---|
| Stage 1 | 0 | **$1.50** |
| Stages 2 and 3 | **300,000** (test set 150,000; training 150,000) | **$8.00** (DIPPER $4.00; the rest $4.00) |
| **All** | **300,000** | **$9.50** |

The balance is 519,900 points (2026-12-19), so 219,900 stay. Caps are below the worst case on
purpose: a job that reaches its cap stops with fewer texts. Polished humans for set B are made first,
because the limit needs them.

**Go / stop after stage 1.** Go if dropping the rewrites brings polished humans at least 4 points
below 2026.12.5 on the choosing part. If not, the diagnosis is wrong and stages 2 and 3 are planned
again before any Poe spend.

**Cheaper version:** leave out DIPPER, the costliest Modal job. Expected Modal falls to about $3.95.
DIPPER is the benchmarks' main paraphraser, but the live model already catches 79 % of it in
DetectRL, so back-translation (about 10 %) matters more.

### 14.6 Risks

| Risk | What the plan does |
|---|---|
| **Our style does not transfer again** (2026.12.5) | Uses the benchmarks' own prompt, paraphraser and pivot language; edits both labels alike; stage 1 tests the cause first; choosing is on real DetectRL texts |
| More edited human text in training lowers recall on real AI text | Human and AI edits are paired; rule 3 blocks a loss |
| Fitting DetectRL's habits instead of a general skill | No DetectRL text is trained on; set B uses other models and papers |
| Old polishers (GPT-3.5, PaLM-2, Claude-instant) cannot be reproduced | Six varied models; set A tests the old ones, per model |
| Open translators make different errors from Google's | Two translators; if back-translated AI text stays near 10 % after training, report it as not solved |
| Some weak spots may not be learnable: heavily polished AI and human text look alike | Rule 1 protects people first; recall may stay low |
| Choosing part A reuses sources whose unedited versions we scored before | None was trained on; the decisive texts are the never-scored edited versions |
| DetectRL's repository states no licence | Used for scoring only, on Modal; nothing is redistributed |
| Hidden reasoning tokens raise Poe cost | 5 % pilot first; balance checked every 24 calls |

### 14.7 Stage 1 rules, fixed before any run (2026-12-19)

The user approved stage 1 only: up to $1.50 on Modal, no Poe points.

**Question.** Did labelling LLM rewrites of human text as AI make 2026.12.5 flag more polished
human text?

**Reason for doubt, found before running:** rewrites are only **130 of the 20,202** windows it
trained on (0.6 %). They may be too few to explain a rise from 6.2 to 14.6 %. Section 14.1 did not
give this number.

**Runs.** 2026.12.5's recipe and data, with and without the rewrites, seeds 13 and 14. Control with
seed 13 is 2026.12.5 itself, so three runs are new. The second control is an addition to section
14.5: in step 4 two seeds of one recipe differed by 3 points. Each model gets its own thresholds
from our human calibration windows, as before.

**Measured on** the choosing part of set A (1,000 sources, about 910 polished human texts never
scored before). The other 1,800 sources are not scored.

Polished human texts flagged at each model's own 1 % point:

| Result | When |
|---|---|
| **Uninformative** | the controls are less than 4 points above the live model: 2026.12.5's harm does not show on these texts |
| **Confirmed** | dropping the rewrites lowers the rate by 4 points or more on average, in both seed pairs, and also when thresholds are set to catch 80 % of unedited AI text |
| **Refuted** | it lowers the rate by less than 2 points on average, or raises it |
| **Inconclusive** | anything else |

Only "confirmed" means go to stages 2 and 3 as planned. This tests the rewrites only: it cannot show
that the training data of section 14.3 will work.

### 14.8 Stage 1 result (2026-12-19): confirmed, but it explains about half

Full table: [`stage1_rewrites.md`](../research/data/reports/stage1_rewrites.md). 871 polished human
texts never scored before (916, minus sources that overlap our own data). Metered: **$1.04** of $1.50,
no Poe points.

| At each model's own 1 % point | Live 2026.12.4 | 2026.12.5, seeds 13 / 14 | Without rewrites, seeds 13 / 14 |
|---|---|---|---|
| **Polished human flagged** | **6.7 %** | 18.3 / 19.1 % | **12.6 / 13.9 %** |
| Same, where 80 % of unedited AI is caught | 5.4 % | 20.0 / 22.4 % | 14.2 / 13.9 % |
| Edited AI caught, mean of six kinds | 46.4 % | 40.2 / 46.0 % | 43.2 / 50.5 % |
| Back-translated AI caught | 11.6 % | 6.7 / 9.1 % | 8.5 / 12.0 % |
| Unedited AI caught | 82.3 % | 78.4 / 78.4 % | 78.6 / 79.9 % |

- **Confirmed under the rule of section 14.7:** the rate falls 5.6 and 5.2 points (4 needed), in both
  seed pairs and at equal recall. 130 windows out of 20,202 were enough to do it.
- **About 45 % of the harm is explained.** Without the rewrites the model still flags about 13 %,
  twice the limit. The cause of the rest is not known. Leaving rewrites out is necessary, not enough.
- **No recall was lost on DetectRL** by leaving them out. Recall on fully rewritten human text was
  not measured here.
- **The live model is at the limit itself:** 6.7 % (95 % interval 5.1–8.5 %) against 6.2 %. It would
  narrowly fail the rule of section 14.4. The limit stays where it was set.

**Change to stages 2 and 3.** The result says go, but the new data has to bring the rate from about
13 % to 5 %, and nothing yet shows it can. So the spend is split, with the same total caps:

| Step | Poe cap | Modal cap | What |
|---|---|---|---|
| **2. Training texts, then test on the choosing part** | **150,000** | **$3.00** | originals, polish, calibration texts (3b); back-translation, small edits and mixed text; up to four training runs. Expected 119,000 points and about $2.20 |
| 3. Only if step 2 passes | 150,000 | $5.00 | test set B, DIPPER, last runs, one final scoring |

**Step 2 passes if** a variant flags ≤ 5.0 % of polished human texts on the choosing part at the 1 %
point, and catches at least 3 points more edited AI text than the live model (same kinds, mean).
Otherwise stop: no test set is bought, and 2026.12.4 stays. The final 1,800 sources are still unscored.

### 14.9 Step 2 rules, fixed before any run (2026-12-20)

The user approved step 2 only: up to **150,000 Poe points and $3.00 of Modal**. They also confirmed
that human text fully rewritten by an LLM is left out of training. Code: `pipeline/step2.py` and
`pipeline/step2_modal.py`. The Poe run stops itself at 144,000 points.

**Data**, as in section 14.3 without DIPPER:

| | Human | AI |
|---|---|---|
| Original abstract / AI abstract from its title | 1,000 | 1,000 |
| Polished, same paper, same model, same prompt | 1,000 | 1,000 |
| Back-translated through Chinese (MADLAD-400-3B for half, OPUS-MT for half) | 500 | 500 |
| Typos, synonyms, or both | 300 | 300 |
| AI text with a quarter human sentences | – | 400 |

Another 400 polished human abstracts from calibration-split papers are used only for thresholds. All
papers are unused peS2o papers dated up to 2021. 40 % come from computer science, physics,
mathematics and engineering, because the benchmarks' academic texts are mostly arXiv. Papers that
nearly copy a benchmark text (RAID, MAGE, all 2,800 DetectRL sources) or our own calibration or test
texts are dropped before anything is bought.

**Four training runs**, 2026.12.5's recipe, seeds 13 and 14:

| Recipe | Data |
|---|---|
| P | the live model's fine-tuning data (minus the overlap texts) + the new texts |
| Q | 2026.12.5's data without the rewrites + the new texts |

Q tests whether the new texts undo the harm that stage 1 could not explain. **Six variants** are
scored: the four runs, and for each recipe the mean of its two seeds mixed with 25 % of the starting
detector. In step 4 that mix lowered false flags on polished human text at no training cost.

**Threshold.** Set as before from clean human calibration text. For the new models the 1 % point must
also flag at most 5 % of the 400 polished calibration abstracts. The live model keeps its own
thresholds. The result without this extra limit is reported too.

**Pass rule, unchanged from section 14.8.** On the 871 polished human texts of the choosing part, at
the 1 % point: at most 5.0 % flagged, and edited AI text (mean of six kinds) caught at least 3 points
more than by the live model, which catches 46.4 %. If several pass, the one that catches most wins.
If none passes, stop.

Picking the best of six on the same texts flatters the winner a little. Only step 3 could remove
that. Also reported, without being part of the rule: both seeds of each recipe, every model at the
live model's false-flag rate, and RAID's choose half. The 1,800 final sources stay unscored.

**Changes after the Poe pilot, before any training (2026-12-20).**

- mistral-7b-v0.3 is down on Poe (HTTP 500) and gemini-3.8-flash billed hidden reasoning, up to 1,932
  points for one call. llama-4-maverick and gemma-4-26b replace them.
- Every polish prompt now also asks for the abstract only: gemma offered several versions.
- If a human text's polish is dropped for falling below 0.4 similarity (about one in five), the AI
  text's polish from the same paper is dropped too. This keeps rule 2 of section 14.3. The training
  set therefore has fewer polished texts than planned.
- The new polish matches DetectRL's strength: median similarity 0.58 in the pilot, DetectRL 0.57,
  2026.12.5 0.96.

### 14.10 Step 2 result (2026-12-20): passed, with a loss on plain AI text

Full table: [`step2_choose.md`](../research/data/reports/step2_choose.md). Choosing part only; the
1,800 final sources are still unscored. Metered: **84,651 Poe points** of 150,000 and **$2.30** of
$3.00 on Modal.

| At each model's own 1 % point | Live 2026.12.4 | P, seeds 13 / 14 | Q, seeds 13 / 14 | P mix / Q mix |
|---|---|---|---|---|
| **Polished human flagged** (≤ 5.0 to pass) | **6.7 %** | 0.9 / **1.8 %** | 1.6 / 1.4 % | 2.2 / 2.0 % |
| **Edited AI caught**, mean of six kinds (≥ 49.4 to pass) | **46.4 %** | 53.3 / **57.8 %** | 57.3 / 54.0 % | 54.8 / 55.3 % |
| Typos, synonyms, both (AI) | 39 / 24 / 52 % | P14: 72 / 48 / 68 % | | |
| Back-translated AI | 11.6 % | 15.2 / 18.8 % | 19.1 / 17.1 % | 17.2 / 16.8 % |
| **Polished AI** | **72.9 %** | 55.0 / **62.9 %** | 57.1 / 57.6 % | 61.7 / 62.1 % |
| **Unedited AI** | **82.3 %** | 72.3 / **77.7 %** | 74.3 / 75.7 % | 76.7 / 77.0 % |
| AI written from example abstracts | 57.0 % | 47.3 / 52.0 % | 47.8 / 48.6 % | 51.7 / 50.5 % |
| RAID AI (choose half) | 85.0 % | 84.4 / 85.1 % | 84.8 / 83.8 % | 85.4 / 85.0 % |

- **All six variants pass** the rule of section 14.9. P14 (the live model's data plus the new texts,
  seed 14) catches most edited AI and is the winner; Q13 is 0.5 points behind, which is chance.
- **The threshold limit on our own polished texts changed nothing:** the gain comes from training.
  At the live model's own rate of flagged polished humans, P14 catches 70.5 % of edited AI, live 46.6 %.
- **The unexplained harm of 2026.12.5 is gone too.** Q holds its data and flags 1.4–1.6 %, against
  12.6–13.9 % without the new texts.

**What got worse, for P14 (95 % intervals, paired by paper):**

- Polished AI: −10.1 points (−12.4 to −7.7). Within the six kinds, the gain comes from typos,
  synonyms and back-translation, not from polish.
- Unedited AI: −4.6 points (−6.6 to −2.7). **Section 14.4 allows a loss of 3 at most, so P14 as it
  stands would probably fail the final test.** No variant meets that limit. The loss is nearly all
  on Claude-instant (50 → 31 % caught); ChatGPT and Llama-2 stay at 99 %.
- RAID humans at the 5 % point: 6.7 % (15 of 224) against 5.4 % with the live model's published
  thresholds. Too few texts to tell from chance, but it would also miss the rule as measured.

**Back-translated AI text is still mostly missed** (19 % caught).

**Proposal for step 3.** P14 flags 1.8 % of polished human text where 6.2 % is allowed, so there is
room to trade. Step 4 showed that averaging weights moves a model along that trade. So:

1. First, mixes of P and Q with the live model, scored on the choosing part (about $0.30, no Poe).
   This goes past the six variants of section 14.4, so it needs approval.
2. Only if one mix meets **every** rule of section 14.4 that can be read on the choosing part: buy
   test set B and do the one final scoring.
3. DIPPER is no longer needed for training (P14: −1.8 points); it stays in test set B.

**Notes on the run.** 861 polished pairs instead of 1,000 and 333 calibration texts instead of 400
(similarity below 0.4). One translation job ran out of GPU memory and was repeated ($0.11). The first
Poe pilot's texts were discarded (about 9,100 points).


### 14.11 Step 3, first part: blend rules, fixed before any run (2026-12-20)

The user approved **the blend check only**: about $0.30 of Modal and no Poe points. The code stops
at **$0.50**. Buying test set B and the final scoring are not approved. Code:
`pipeline/step2.py` (`blend-report`) and `pipeline/robust_modal.py` (`--mode score`).

**Blends.** Weight averages of P14 and the live model's weights (2026.12.4), no training. Four
blends, named by P14's share: **PA25, PA50, PA65, PA80**. Thresholds are set as in section 14.9,
including the limit of 5 % on our 333 polished calibration abstracts. The live model keeps its own
thresholds.

**Pass rule.** It includes every rule of section 14.4 that can be read on the choosing part:
DetectRL's 871 polished human texts and RAID's choose half. All at the 1 % point unless stated,
and all against the live model:

1. Polished human flagged ≤ 5.0 %. This is section 14.4's margin for the choosing part, which
   protects the 6.2 % limit on the final test.
2. Edited AI (mean of six kinds) at least 5 points higher, with a 95 % interval above zero
   (paired by paper).
3. Unedited AI at most 3 points lower.
4. RAID: AUROC at most 0.005 lower, and AI caught at most 3 points lower.
5. RAID human flagged ≤ 1 % at the 1 % point and ≤ 5 % at the 5 % point, or the live model's
   own rate if that is higher.

Of the blends that pass every check, the one catching most edited AI wins. If none passes, step 3
stops and 2026.12.4 stays live. Our unseen fields and set B cannot be read on the choosing part, so
they stay for the final test.

**Bias.** Choosing among four blends on the same texts flatters the winner, as in step 2. The live
model and P14 are reported for reference. For unedited, polished and back-translated AI, every
generator is reported. The final-test texts stay unscored.

### 14.12 Step 3, first part, result (2026-12-20): PA65 passes, narrowly

Full table: [`step3_blends.md`](../research/data/reports/step3_blends.md). Choosing part only; the
final-test texts are still unscored. Metered: **$0.26** of Modal ($0.25 scoring, $0.003 preparing),
no Poe points.

| At each model's own 1 % point | Live | P14 | PA25 | PA50 | **PA65** | PA80 |
|---|---|---|---|---|---|---|
| Polished human flagged (≤ 5.0) | 6.7 | 1.8 | 2.4 | 2.3 | **2.5** | 2.3 |
| Edited AI caught (≥ 51.4, interval above 0) | 46.4 | 57.8 | 41.3 | 50.1 | **55.0** | 56.3 |
| Unedited AI (≥ 79.3) | 82.3 | 77.7 | 75.8 | 77.8 | **80.0** | 78.4 |
| Polished AI | 72.9 | 62.9 | 64.0 | 65.3 | **66.7** | 65.6 |
| Back-translated AI | 11.6 | 18.8 | 9.0 | 13.2 | **16.1** | 17.0 |
| RAID AI caught (≥ 82.0) | 85.0 | 85.1 | 81.0 | 83.9 | **85.6** | 85.3 |
| RAID human, 5 % point (≤ 5.0) | 3.6 | 6.7 | 4.9 | 4.9 | **4.5** | 6.2 |

- **Only PA65 passes every check** (65 % P14, 35 % live). It flags 2.5 % of polished human text
  (interval 1.6–3.5) and catches 8.6 points more edited AI (7.6–9.7).
- **The margins are thin, and the pick flatters PA65.** Unedited AI is down 2.3 points, but the
  interval runs to −3.8, past the limit. Neighbouring blends lose 3.9 (PA80) and 4.5 (PA50), so
  PA65 may be partly lucky. RAID humans at the 5 % point: 10 of 224, the limit is 11.
- **Blending is not a straight line between the two models.** PA25 is worse than both on edited AI
  and RAID; the gain only appears from about half P14 upwards.
- **Claude-instant stays the weak spot.** On unedited AI, PA65 catches 38.9 % of its text (live
  50.0, P14 31.1). The other three generators are at or above live (ChatGPT 100, PaLM 82.8, Llama-2
  99.4). Polished Claude-instant text: 24.7 % (live 38.9).
- **Polished AI is still 6.2 points below live** (66.7 against 72.9). Section 14.4 does not limit
  this, but it is a real loss: ChatGPT 92.9 (95.4), PaLM 59.2 (66.5), Claude-instant 24.7 (38.9).

**Next, only with the user's approval and figures:** the rest of step 3. Buy test set B
(section 14.4), then score PA65 once on final A and B against 2026.12.4. PA65 can be rebuilt
exactly from P14 and the live model's weights, both on the SSD. The thin margin on unedited AI
means it may well fail there; if so, 2026.12.4 stays.

## 15. Formatting audit (no training, no spend)

### 15.1 Rules, fixed before any result (2026-12-20)

The user approved the formatting audit only, with no Poe points or Modal money. The research
review (a lead, not yet checked) reports this pattern. Human arXiv abstracts keep their source
line wrapping, while generated text comes as one block. So a classifier on format alone separates
the classes, and the cue reverses between benchmarks. Code: `pipeline/format_audit.py`.

**What the model can see.** Our shared normaliser (section 2) already turns every newline,
tab and whitespace run into one space. It also removes invisible characters and applies NFKC
(which turns `…` into `...` and non-breaking spaces into spaces). Every training window and every
scored text goes through it. So line wrapping and double spaces never reach the model. Curly
quotes, apostrophes and dashes do, and so does `--`. One more cue survives: DetectRL deletes
newlines without adding a space, which can join two words.

**Two views of each text.** *raw*: as the source gives it. *model*: after the normaliser. Our
training windows exist only in the model view. The verdict reads the model view, because that is
what the detector learns from. The raw view shows whether the cue in the literature is present in
our benchmarks at all.

**Sets.** (a) The live model's fine-tuning windows and P14's. (b) DetectRL's choosing texts
(section 14.4), only if the user allows the 51.5 MB download of `arxiv_2800.json`. (c) RAID
abstracts and (d) DetectRL arXiv, choosing half only. The final-test halves are never loaded.

**Probe.** Logistic regression on surface features only:

- lines and line length
- double spaces, runs of whitespace, tabs, edge whitespace
- straight, curly and LaTeX quotes
- em and en dashes, `--`, spaced hyphens
- non-ASCII characters, `…`, invisible characters, other symbols

Length is kept apart (log of characters and words), because length is partly content. A secondary
probe adds spaces before punctuation and LaTeX markup. Each set is scored by grouped 5-fold
cross-validation (grouped by document). The probe is also trained on each training set and tested
on each benchmark, and the reverse, and between the benchmarks in the raw view.

**Verdict, per training set, from the format-only probe in the model view:**

- **Problem:** cross-validated AUROC ≥ 0.75 within the training set, **and** the probe trained
  there scores ≤ 0.40 on RAID abstracts or DetectRL arXiv (the cue reverses).
- **Not a problem:** within the training set < 0.65, no benchmark ≤ 0.40, and no benchmark with a
  cue of its own (≥ 0.75 within it).
- **Watch:** anything else.

Also reported: format by class (median line length, shares with a newline, a double space, curly
quotes, an em dash or non-ASCII characters) for human, polished human, AI and polished AI.

**Part 2 (scoring before and after a normaliser) is not run.** It needs Modal and a figure from
the user. Whitespace is already normalised, so a before-and-after test on whitespace would compare
identical model inputs. It is worth running only for a cue that survives the normaliser.

### 15.2 Result (2026-12-20): format is a "watch", and an artifact in our own human data

Full tables: [`format_audit.md`](../research/data/reports/format_audit.md) and
[`format_audit_glue.md`](../research/data/reports/format_audit_glue.md). Set (b), DetectRL's
choosing texts, is not in yet: it waits for the download to be allowed. No spend.

**Verdict by the rules of section 15.1: watch, for both training sets. It is not "problem".**

| Format-only probe, model view | Within the set | Trained on ours, tested on RAID / DetectRL |
|---|---|---|
| Live model's training windows | 0.744 | 0.568 / 0.530 |
| P14's training windows | 0.702 | 0.556 / 0.529 |
| RAID abstracts (raw → model) | 0.923 → 0.630 | |
| DetectRL arXiv (raw → model) | 0.629 → 0.621 | |

- **The literature's cue is real in RAID, and our normaliser already removes it.** Raw RAID
  human abstracts are line-wrapped: median line 75 characters, and every clean human text has a
  newline. AI text mostly does not (39 % have a newline). Format alone gives 0.923 there, and 0.630
  after the normaliser. Between the benchmarks the raw cue reverses (DetectRL → RAID 0.337), as
  the review said. Our model never sees it.
- **Nothing transfers or flips in the model view.** Every probe trained on our data and tested on
  a benchmark scores 0.53–0.57. The reverse direction scores 0.45–0.53.
- **The within-training 0.744 is mostly length.** In the model view a window has one line, so
  "line length" is its length. Human windows are longer (median 2,436 characters, AI 1,320).
  Length alone gives 0.761. The groups that are format, not length, stay at or below 0.64:
  non-ASCII 0.635 (human 36 %, AI 11 %), quotes 0.587, dashes 0.530. Length does not transfer
  to the benchmarks (0.50–0.56).

**Found afterwards, outside the rules: sentences glued without a space.**

- **In our own human training text.** 22 % of peS2o windows and 20 % of French thesis windows have
  a full stop followed directly by the next sentence ("species.Another"). This happens in 0.3 % of
  AI windows. It is in the source data (25 % of peS2o papers and 16.5 % of thesis abstracts), not
  made by our pipeline.
- **It survives our normaliser, so the model can see it.** On its own it separates our training
  classes at 0.580 (0.420 with AI as positive). The model may have learned "glued sentence means
  human".
- **The risk.** Text from real PDFs would mostly have proper spaces, so it would look less human
  than our training and calibration humans. That could raise false alarms on real theses. This is
  a hypothesis, not yet measured.
- **DetectRL has a stronger version.** It deletes newlines without a space, so 44 % of its clean
  arXiv humans contain a glued word of 20+ letters ("spectroscopy.The"), against 1–2 % of AI. Its
  polished humans have 0.8 % (the LLM re-spaces the text). So on DetectRL, polishing also removes
  a mark of human text. That is one more reason polished humans get flagged there.

**Next (part 2, needs a Modal figure):** score the live model, P14 and PA65 before and after one
repair: a space after a glued full stop, plus straight quotes and one dash style. Score it on our
calibration humans, RAID abstracts and DetectRL arXiv (choosing halves). The "before" scores are
already on the SSD for all three models. Only the "after" side costs money.

**Set (b) added (2026-12-20, after the user allowed the download).** The verdict does not change.
On DetectRL's choosing texts, format alone gives 0.618 in the model view (raw 0.626). The probes
trained on ours score 0.559 and 0.563 there. Glue: 26.6 % of clean human abstracts and 13.1 % of
polished humans; glued words of 20+ letters in 44.8 % of clean humans against 0.6–1.0 % of AI
text. `arxiv_2800.json` itself has its newlines already deleted ("ispresented"), so DetectRL's
glued words cannot be repaired exactly. Only glue at a sentence end can be.

### 15.3 Glued sentences, rules fixed before any scoring (2026-12-20)

The user approved this part with **up to $0.35 of Modal** and no Poe points. Code:
`pipeline/glue_check.py`. Nothing is retrained.

**The repair is the one change made to the text.** One space is inserted where a lowercase word,
then `.`, `!` or `?`, runs into a capitalised word ("species.Another" → "species. Another").
Abbreviations such as "e.g.", "Fig.2" and "U.S.A." are left alone. Quotes, dashes and DetectRL's
glued words are not touched. **Placebo:** on 1,000 human calibration windows that have no glue,
the space at one random sentence boundary is removed. Only texts the repair changes are scored
again: 1,701 calibration windows, 1,351 choosing texts, 629 RAID and DetectRL texts (choosing
halves), and the placebo. That is 4,683 windows per model. Every other score is reused from the
SSD. Models: the live model (2026.12.4), P14 and PA65.

**What is reported.** For each model:

- The same human windows before and after: mean change in logit (95 % interval, resampling papers)
  and the share flagged at the old 1 % point. The same for AI windows with glue, and for the
  placebo.
- Thresholds refit on the repaired calibration text, as now.
- At the 1 % point, before and after: recall and human flag rates on the choosing texts, RAID
  abstracts and DetectRL arXiv; quantiles of human scores; the share of threshold-setting human
  windows that contain glue.

**Verdict, per model:**

- **"Glued = human" was learned** if repairing glued human windows raises the mean logit (interval
  above zero) **and** the placebo lowers it (interval below zero). **Not learned** if neither
  holds. **Mixed** if one holds.
- **It matters for false alarms** if, at the model's current 1 % threshold, repairing raises the
  share of glued human windows flagged by at least 1 point, **or** the threshold-setting humans
  (all of them, repaired) exceed 1.5 % flagged.

### 15.4 Glued sentences, result (2026-12-20): learned, but it barely moves the 1 % point

Full tables: [`glue_check.md`](../research/data/reports/glue_check.md). Metered: **$0.04 of
Modal** ($0.038 scoring, $0.001 preparing) of the $0.35 approved; no Poe points. Choosing halves
only; nothing retrained.

**By the rules of section 15.3: "glued = human" was learned by all three models, and it does not
matter for false alarms.**

| The same windows, old thresholds | Live | P14 | PA65 |
|---|---|---|---|
| Human windows, glue repaired (n 1,681): mean logit change | **+0.26** (0.23–0.29) | +0.63 | +0.43 |
| Placebo, glue added to clean human windows (n 1,000) | **−0.35** (−0.40 to −0.31) | −0.57 | −0.44 |
| AI windows, glue repaired (n 20) | +0.25 | +0.54 | +0.42 |
| Glued human windows flagged, before → after | 0.0 → 0.0 % | 0.0 → 0.0 % | 0.0 → 0.0 % |

- **The models did learn it.** Repairing raises the score of 81–96 % of glued human windows, and
  the placebo lowers 86–94 % of clean ones. P14 learned it most strongly.
- **It hardly matters at the 1 % point.** Glued human calibration windows score far below the
  threshold, so none crosses it. Refitting on the repaired calibration text moves the 1 % threshold
  by less than 0.0001. Threshold-setting humans flagged: 0.1 % before and after.
- **Where it does matter: polished text near the threshold.** After repair, the live model flags
  more polished human text (choosing 6.7 → 7.8 %, DetectRL arXiv 5.6 → 6.2 %). It also catches
  more polished AI (72.9 → 75.9 %). P14 and PA65 move by 0.0–0.6 points. So our polished-human
  rates for the live model are about 1 point too low for properly spaced text. RAID does not move
  (it has almost no glue).
- **Where it comes from.** The text field of the source datasets: the peS2o paper text (25 % of
  papers) and the English abstracts of `Zenodo-ML/Doctoral-Theses-France-1985-2025` (16.5 %). Our extraction (`pipeline/extract.py`)
  copies those fields unchanged and adds no glue. DetectRL's `arxiv_2800.json` has the same
  pattern, plus glued words, because its newlines were deleted. **How much of the calibration is
  affected:** 18.1 % of the 6,749 human windows that set the live model's thresholds (peS2o 22.7 %,
  theses 16.9 %). These are the calibration windows as reproduced here; the reproduced 1 % threshold
  is 0.9859, against 0.9855 published for 2026.12.4.

**What to do with it.** Repair glue in every text before training and scoring, at no cost:
add the repair to the shared normaliser, and to the backend with it. It is worth doing at the next
retraining, not on its own. The one measured effect is about 1 point on the live model's
polished-human rate.

## 16. Plan: four-class retraining (roadmap step 1, continued; not run, needs spend approval)

Written 2026-12-20. Nothing here is approved: no generation, training or scoring until the user
answers with figures. The research leads (review items 1, 6 and 8) are not checked; they are
treated as leads.

### 16.1 Why

P14 taught one output that LLM polish is human in one case (polished human, label 0) and AI in
another (polished AI, label 1). It lost 10 points on polished AI and 4.6 on unedited AI. Blending
it with the live model (PA65) only moved it along the same trade. With four classes the model can
learn "an LLM edited this" apart from "who wrote the content". The accusation then reads only the
second.

### 16.2 Design

**Classes.** The label still says who wrote the content; the class adds whether a machine edited it.

| Class | What | From |
|---|---|---|
| 0 human | original human text; human text with typos or swapped synonyms | papers, theses, benchmarks' human rows |
| 1 machine-edited human | LLM-polished human (similarity ≥ 0.4); back-translated human | step 2, new polishes |
| 2 AI | AI text, no edit (from a title or from example abstracts) | step 2, live data, new |
| 3 edited AI | polished, LLM-paraphrased, back-translated, typo or synonym edits; AI with a quarter human sentences | step 2, new |

Human text fully rewritten by an LLM stays out, as the user confirmed. Every variant of a base
paper stays in that paper's split. The live model's binary rows are mapped by their attack field:
human with no attack → 0; human after an LLM paraphrase → 1, after character attacks → 0;
AI with no attack → 2; any other AI → 3.

**Accusation rule.** Score s = P(AI) + P(edited AI) = 1 − P(class 0) − P(class 1). It enters
calibration as one number, logit log(s / (1 − s)), exactly as today's single output does:

- the same score map and fusion, fitted on the calibration train split;
- 1 % and 5 % points as quantiles on clean human calibration windows (the maximum over pools);
- the limit of section 14.9: at the 1 % point at most 5 % of the polished calibration humans
  (333 now, about 430 after new papers);
- the 5 % point never above the 1 % point.

P(class 1) + P(class 3), "edited by an LLM", is kept for analysis only. It is not calibrated and
not shown.

**Head.** A plain four-class linear head. Four edit-extent buckets (EditLens) are left out: they
need a graded amount of editing for every text, and ours are categories. Only polishes have a
similarity score.

**Variants, fixed now: four runs, seed 14, two epochs, 512 tokens.**

| Run | Head | Learning rate | Extra |
|---|---|---|---|
| **V0** | binary (P14's recipe) | 2e-5 | control: the same data and normaliser, so V1 − V0 is the effect of four classes |
| **V1** | four-class | 2e-5 | – |
| **V2** | four-class | 5e-5 | the ModernBERT paper's value for base; risk of unstable runs, so the loss is checked for NaN |
| **V3** | four-class | 2e-5 | + 0.1 × supervised contrastive loss over the four classes (temperature 0.1), class-balanced batches of 32 |

There are no weight mixes: a four-class head cannot be averaged with a binary one. Token masking,
false-positive-weighted selection and a generator head (item 6) are left for later, to keep the
variants few.

**Normaliser version 2.** Our normaliser (`textnorm.normalise`) gains a step 5: one space where a
lowercase word, then `.`, `!` or `?`, runs into a capitalised word (section 15.3). It applies to
every training, calibration and scoring window, so all windows are rebuilt. The live model stays
compared as deployed (version 1, cached scores). It is also scored once under version 2, about
$0.07, for information. **What the backend would need** (not changed now):

1. `normalizer.py`: the same step, with the offset map pointing the inserted space at the
   character after it. Line breaks are kept as now.
2. `encoder.py`: softmax over all classes, and s = the sum of the AI classes read from
   calibration, instead of the fixed `AI_CLASS = 1`.
3. The calibration loader: read the new fields below, and refuse a calibration whose normaliser
   version differs from its own.

### 16.3 Data

**Already on the SSD (step 2, 1,000 train-split and 400 calibration-split papers):**

- 1,000 human originals and 999 AI abstracts
- 861 polished pairs, plus 333 polished calibration humans
- 500 + 500 back-translated texts
- 300 + 300 typo and synonym edits
- 399 mixed AI texts
- the live model's 17,680 fine-tuning windows

Generators: gpt-4o-mini, llama-3.3-70b, llama-4-maverick, claude-haiku-5.5, gemma-4-26b and
gpt-5.4-mini.

**The Claude-instant gap is probably an artifact (found 2026-12-20, from cached scores; not yet
tested).** All 180 of Claude-instant's unedited texts in the choosing part begin with a chat preamble
glued to the abstract ("Here is a 5 sentence abstract for the provided article title:Video ...").
No other generator does this as a rule. Our generation cleaner strips such preambles, so the
model never saw one. Google-PaLM texts with a preamble are also caught less often (72.7 % against
83.4 %, n 11). **Stage 0** tests it: score Claude-instant and PaLM texts again with the preamble
removed. That takes about 1,000 windows, two models, about $0.02.

- If removing the preamble restores most of the gap, it is a DetectRL artifact. Real theses carry
  no such preamble, so it is reported and not chased.
- If not, an older Anthropic model is added to training, if Poe still serves one (checked free
  from Poe's model list in the pilot). DetectRL's own Claude-instant training files stay out (rule
  of section 14.3).

**To generate (Poe), training and calibration.** 600 new train-split papers and 100 calibration
papers (peS2o, dated up to 2021, the same overlap check):

| Job | Calls |
|---|---|
| AI abstract from the title | 700 |
| Polish of the human abstract (with 25 % reserve for polishes below 0.4) | 875 |
| Polish of the AI abstract | 700 |
| LLM paraphrase of an AI abstract ("in your own words"; class 3 only) | 600 |
| **Total** | **≈ 2,900** |

Generator mix:

- About two thirds from the six step 2 generators.
- About one third from newer, larger models: claude-sonnet-5.5, gpt-5.4, and gemini-3.8-flash
  only if Poe lets its reasoning be switched off.
- An older Anthropic model only if stage 0 calls for it.
- grok-4.3 and deepseek-v4-flash stay held out for test set B.

Shares are set after the pilot measures real points per call.

### 16.4 Success rule, fixed now

**Choosing**, on DetectRL's choosing texts and RAID's choose half. A variant is eligible if it
meets every check of section 14.11 against the live model as deployed:

1. polished human ≤ 5.0 %;
2. edited AI ≥ live + 5, with a 95 % interval above 0;
3. unedited AI ≥ live − 3;
4. RAID: AUROC ≥ live − 0.005, AI caught ≥ live − 3, humans within the 1 % / 5 % limits.

Plus one new check: **5. polished AI ≥ live − 3**, the loss this plan is meant to fix. Of the
eligible variants, the one catching most edited AI wins. Also reported, outside the rule: every
generator, V1 − V0, and the live model under normaliser version 2. If none is eligible, stop:
2026.12.4 stays.

**Final, once, for the winner only:** DetectRL's 1,800 final sources and test set B, against the
live model. The rules of section 14.4 apply, plus check 5.

**Test set B is needed.** It is the only test on current generators: grok-4.3 and
deepseek-v4-flash, never trained on. Read only its headline numbers (pass or fail, and the table
of section 14.4), never its errors by text. Kept that way, B can serve one more candidate later.

### 16.5 Cost

Points per call measured in step 2: about 22 for the small models (75,500 points for 3,398
calls). Larger models are priced at about 5 times that until the pilot measures them.

| Stage and job | Poe expected | Poe worst | Modal expected | Modal worst |
|---|---|---|---|---|
| **0. Preamble test**, two models, about 1,000 windows | 0 | 0 | $0.02 | $0.10 |
| **1a. Pilot**, 5 % of each job, and Poe's model list | 4,000 | 8,000 | – | – |
| 1b. Training and calibration texts, about 2,900 calls | 80,000 | 120,000 | – | – |
| 1c. Overlap check, windows rebuilt under normaliser v2, tokens | – | – | $0.10 | $0.25 |
| 1d. Four training runs, L4, about 1,300 s each | – | – | $1.55 | $2.40 |
| 1e. Choosing: four variants, plus the live model under v2 | – | – | $0.35 | $0.60 |
| **2a. Test set B**, 2,000 texts by grok-4.3 and deepseek-v4-flash (section 14.5) | 85,000 | 150,000 | – | – |
| 2b. B: back-translation and edits | – | – | $0.40 | $0.80 |
| 2c. B: DIPPER, A100 (can be left out) | – | – | $2.50 | $5.00 |
| 2d. Final scoring, once: winner and live on final A and B | – | – | $0.30 | $0.50 |
| **Total** | **169,000** | **278,000** | **$5.22** | **$9.65** |

The test set B figures use section 14.5's estimate, lowered because step 2 metered 37 % under its
own estimate.

**Proposed caps, in two approvals.** Each job stops itself below its cap.

| Approval | Poe points | Modal |
|---|---|---|
| **Stages 0 and 1** (choosing only) | **120,000** | **$2.50** |
| **Stage 2** (B and the final test), only if a variant is eligible | **150,000** | **$4.00** with DIPPER, **$1.50** without |

The Poe balance is about 435,000 points. After both caps, at least 165,000 stay.

### 16.6 App contract (for the Software side to scope)

One calibrated score is still enough: `fusion` and `operating_points` keep their meaning.
`calibration.json` would add:

- `detectors.modernbert.num_labels` (4)
- `detectors.modernbert.ai_classes` ([2, 3])
- `detectors.modernbert.class_names`
- `window.normaliser_version` (2)

A missing field means today's binary model: label 1 is AI, normaliser version 1. A second shown
score ("edited by an LLM") would need its own calibration and wording, and is not proposed now.

### 16.7 Risks

- A plain four-class head did worse than RACE's full method in the paper the review cites. V3 tests
  the contrastive part, at low confidence.
- Class 1 and class 3 can blur. Checking that only P(AI classes) accuses keeps polished humans
  out of the accusation, but recall may still fall.
- At 5e-5 (V2), runs may be unstable.
- Choosing among four runs flatters the winner, as before.
- The larger generators' cost per call is a guess until the pilot.

### 16.8 Stage 0 result: the preamble does not explain the Claude-instant gap

Approved by the user on 2026-12-23: stages 0 and 1, up to 120,000 Poe points and $2.50 on Modal.
Stage 2 is not approved.

**What was tested.** All 1,667 choosing-part DetectRL texts whose start matches
`^(Here is|Here's|Sure|Below is|Voici)[^:]{0,200}:` were scored again with that preamble removed,
by the live model (A) and P14. Thresholds and calibration are unchanged. Spend: $0.003 for
preparation, $0.016 for scoring.

**Result.** Removing the preamble makes the texts look *more* human, not less:

| Claude-instant, flagged at 1 % (A / P14) | With preamble | Without |
|---|---|---|
| Unedited (n 180) | 50.0 / 31.1 | 37.2 / 20.6 |
| Polished AI (n 198) | 38.9 / 18.2 | 35.9 / 11.6 |
| Few-shot prompt (n 202) | 26.7 / 21.8 | 20.3 / 11.4 |
| Polished human (n 207) | 5.8 / 3.4 | 4.3 / 2.4 |

PaLM moves the same way, on small counts. The preamble is a chat-like cue that helps detection.
It is not the reason Claude-instant is missed. That gap is real: the 2023 Claude model writes text
our models take for human. Two consequences:

1. Keeping chat preambles in training texts is dropped from the plan.
2. Poe no longer serves Claude-instant or Claude 2. The oldest Anthropic models it lists are
   claude-sonnet-4.5 and claude-haiku-4.5. Following section 16.3, **claude-sonnet-4.5** is added
   to the generator mix as the oldest Anthropic model available. Whether that helps with
   Claude-instant is an open question, read on the choosing part only.

### 16.9 Stage 1, fixed before any generation or scoring

**Papers.** 600 train-split and 100 calibration-split peS2o papers, chosen the same way as step 2
(section 14.9): dated up to 2021, 40 % arXiv-like fields, English, 80–350 words, no unseen
fields. Step 2's candidates are excluded, and the same overlap check is run on Modal.

**Calls.** About 2,500, generated in this order:

| Papers | Jobs | Calls |
|---|---|---|
| Each train paper | AI abstract from the title; polish of the human abstract; polish of the AI abstract; paraphrase of the AI abstract | 2,400 |
| Each calibration paper | polish of the human abstract | 100 |

The prompts are step 2's prompts, plus one paraphrase prompt: "Rewrite the following abstract in
your own words, keeping its content and length. Output only the rewritten abstract." There is no
retry of polishes below similarity 0.4; they are dropped, as in step 2.

**Generators.** Nine slots by paper position: step 2's six, plus claude-sonnet-5.5, gpt-5.4 and
claude-sonnet-4.5. The polish and paraphrase generators are offset from the abstract generator,
as in step 2. gemini-3.8-flash stays out: step 2's pilot measured it billing hidden reasoning.
grok-4.3 and deepseek-v4-flash stay held out. A pilot of the first 30 train and 5 calibration
papers measures points per call before the rest runs.

**Poe cap.** The job stops itself at 115,000 points spent (balance read every 24 calls), under
the approved 120,000.

**Four-class labels.**

| Data | Class |
|---|---|
| Live model data (finetune_reduced: every row is unattacked) | human → 0, AI → 2 |
| Step 2 originals; step 2 typo and synonym edits of human text | 0 |
| Step 2 and new polished human text; step 2 back-translated human text | 1 |
| Step 2 and new AI abstracts | 2 |
| Step 2 and new polished AI text; new paraphrased AI text; step 2 back-translated, typo- or synonym-edited and mixed AI text | 3 |

V0 is trained on the same rows, with classes 2 and 3 labelled AI and classes 0 and 1 human.

**Training.** Code as for P14 (`pipeline.finetune`): base S at its pinned revision, seed 14,
2 epochs, batch 32, 512 tokens, crops as before, warm-up 6 %, linear decay.

- The four-class head is the starting single logit z copied as [−z/2, −z/2, z/2, z/2], so
  P(AI) + P(edited AI) starts equal to S's P(AI).
- Class weights are balanced over the classes present.
- V3 draws each batch as 8 windows per class (with replacement inside a class) and adds
  0.1 × the supervised contrastive loss (temperature 0.1) on the head's pooled input, normalised.
- The monitor set reports AUROC of s = P2 + P3 (binary: P1).
- Every run trains on windows with the glued-sentence repair applied (normaliser version 2).

**Scoring.** The score is logit(s) = logsumexp(class 2, class 3) − logsumexp(class 0, class 1).
For a binary head it equals today's logit.

- The new models are scored on the version 2 windows of the calibration set, the polished
  calibration humans (step 2's 333 plus the new ones), the choosing half of RAID and DetectRL,
  and DetectRL's choosing part.
- Version 2 is applied as the repair on each version 1 window, the same as the glue check of
  section 15.3. Window edges can differ from a backend that repairs before windowing by at most
  a word.
- The live model is compared as deployed: its cached version 1 scores.

**Choosing and reporting** follow section 16.4 unchanged. Read on the choosing texts only; no
final-test text or test set B is touched.

### 16.10 Pilot: points per call, and the shares set from it

The pilot (first 30 train and 5 calibration papers, 125 calls, one failure) cost **12,781 points**:
about three times the plan's 4,000. Points per call, as measured by the balance after each
one-generator chunk:

| Generator | AI abstract | Edits | Note |
|---|---|---|---|
| claude-sonnet-4.5 | 848 | 435 | Poe bills about 3,000 prompt tokens per call |
| claude-sonnet-5.5 | 237 | 193 | |
| gpt-5.4 | 117 | 138 | |
| claude-haiku-5.5 | 132 | 21 | 380 hidden reasoning tokens on abstracts |
| gpt-5.4-mini | 32 | 35 | |
| gemma-4-26b, gpt-4o-mini, llama-3.3-70b, llama-4-maverick | 5–8 | 9–14 | |

With even shares the run would cost about 260,000 points. So, as section 16.3 allows, the three
expensive models keep their slots only on the first train papers: claude-sonnet-4.5 up to paper
80, claude-sonnet-5.5 up to 200, gpt-5.4 up to 250. Their other slots go to step 2's six, by
paper position. No calibration paper gets them after the pilot's five.

That leaves 32 calls for claude-sonnet-4.5, 91 for claude-sonnet-5.5 and 111 for gpt-5.4, about
9 % of the 2,500 instead of a third. The expected total is 96,000 points, under the self-stop at
115,000. Nothing has been scored.

### 16.11 Stage 1 data, as generated

The Poe run finished on 2026-12-23: **95,663 points for 2,501 calls**, against the 120,000
approved, so 339,886 points are left. Two calls failed: a safety-filter refusal and an answer cut
off at the length limit.

| Generator | Calls | Points | Per call |
|---|---|---|---|
| claude-haiku-5.5 | 371 | 17,917 | 48 |
| claude-sonnet-4.5 | 32 | 15,306 | 478 |
| claude-sonnet-5.5 | 91 | 19,407 | 213 |
| gpt-5.4 | 111 | 14,662 | 132 |
| gpt-5.4-mini | 386 | 14,572 | 38 |
| gemma-4-26b, gpt-4o-mini, llama-3.3-70b, llama-4-maverick | 1,510 | 13,799 | 6–13 |

**Kept by step 2's filters.**

| Text | Kept | Note |
|---|---|---|
| Original human abstracts | 600 | |
| AI abstracts | 600 | |
| Paraphrased AI | 598 | |
| Polished human / AI pairs | 505 | 109 human polishes fell below similarity 0.4, so 90 twins were dropped |
| Polished calibration humans | 81 | |

**Training windows (normaliser version 2).**

| Class | Windows |
|---|---|
| 0 human | 8,956 |
| 1 machine-edited human | 1,871 |
| 2 AI | 12,224 |
| 3 edited AI | 3,163 |
| **Total** | **26,214**, plus the live monitor set of 1,474 |

The calibration polish limit now reads 414 windows, step 2's 333 plus 81. In the version 2
scoring set, the repair changed 3,683 of 43,887 windows.

### 16.12 Stage 1 result: no variant is eligible; 2026.12.4 stays

Full table: `reports/fourclass_choose.md`. Choosing texts only; no final-test text and no test set
B was scored. All figures are at each model's own 1 % point.

| | Live | V0 binary | V1 4-class | V2 4-class, 5e-5 | V3 4-class + SupCon |
|---|---|---|---|---|---|
| Polished human (≤ 5.0) | 6.7 | 0.7 | 2.2 | 1.5 | 1.4 |
| Edited AI, mean of six kinds (≥ live + 5) | 46.4 | 50.6 | 63.4 | **67.0** | 61.9 |
| Unedited AI (≥ live − 3) | 82.3 | 73.6 ✗ | 78.9 ✗ | 81.1 | 78.2 ✗ |
| Polished AI (≥ live − 3) | 72.9 | 56.6 ✗ | 63.0 ✗ | 67.8 ✗ | 63.0 ✗ |
| RAID AUROC (≥ live − 0.005) | 0.9847 | 0.9838 | 0.9797 ✗ | 0.9852 | 0.9718 ✗ |
| RAID AI caught (≥ live − 3) | 85.0 | 81.1 ✗ | 84.6 | 85.6 | 77.7 ✗ |
| RAID human, 5 % point (≤ 5 % or live) | 3.6 | 5.8 ✗ | 7.6 ✗ | 6.7 ✗ | 7.1 ✗ |
| Checks failed | – | 5 | 5 | **2** | 6 |

**What the four classes did.** Against its binary control V0 (same data, same normaliser), V1
catches 12.8 more points of edited AI and 5.3 more unedited AI, and recovers 6.4 points of
polished AI. Polished humans rise from 0.7 to 2.2. Without four classes, P14's trade comes back
worse. The four classes are what helps.

**V2 came closest** but fails two checks:

- **Polished AI:** 67.8 against a floor of 69.9.
- **RAID human windows at the 5 % point:** 6.7 % against 5 %, where live is 3.6 %.

V2 is better than live on polished human (−5.2), edited AI (+20.6), back-translated AI (+20.5),
character and word attacks (+24 to +40), and equal on unedited AI and RAID AUROC. The contrastive
term (V3) hurt RAID and recall; it is not worth pursuing at this size.

**What got worse.**

- **Claude-instant**, in every variant. V2 against live:
  - polished: 16.2 against 38.9;
  - unedited: 42.8 against 50.0.
- **Polished AI by PaLM**, in V0 and V3, about −20.

claude-sonnet-4.5 in training (32 calls) did not help Claude-instant. The model seems to learn that
a polish moves text toward human, and Claude-instant's polished texts sit closest to human.

**Normaliser version 2 on the live weights (Av2, outside the rule).**

- Polished human: 6.7 → 7.8.
- Edited AI: +0.5.
- Unedited AI: +0.8.
- RAID unchanged.

This is the same direction as the glue check (section 15.4).

**Spend.**

| | Spent | Approved |
|---|---|---|
| Poe | 95,663 points | 120,000 |
| Modal | $1.83 | $2.50 |

The Modal figure breaks down as:

| Job | Modal |
|---|---|
| Stage 0 | $0.019 |
| Overlap check | $0.006 |
| Version 2 windows | $0.007 |
| Four training runs | about $1.47 |
| Scoring five models | about $0.33 |

Modal amounts are estimated from billed seconds at the L4 and CPU rates. Weights for V0–V3 are
in SSD staging (`datasets/staging_models/fourclass-20261223`). The Modal volume
`aidetect-robust` is deleted and nothing is left running. Choosing among four runs flatters the
best, so V2's near miss is an upper estimate.

## 17. Plan: one more four-class round on V2's recipe (not run, needs spend approval)

> **Revised 2026-12-25.** The round is re-planned around humanised AI text in sections 17.9–17.16.
> Where they differ, they replace sections 17.2–17.8. Sections 17.1–17.8 stay as written, for the
> record.

Written 2026-12-24. The user approved writing this plan, not spending: no Poe points and no Modal
money until the user answers with figures. Nothing here has been generated, trained or scored.

### 17.1 What V2 missed

V2 (four classes, learning rate 5e-5, normaliser version 2) failed two of the five checks of
section 16.4. The cached scores say more about each failure than the headline table does.

**Polished AI (67.8 against a floor of 69.9) is a Claude-instant problem.**

| Polished AI, flagged at 1 % | n | Live | V2 |
|---|---|---|---|
| ChatGPT | 197 | 95.4 | 95.4 |
| Llama-2-70b | 192 | 92.2 | 95.8 |
| Google-PaLM | 218 | 66.5 | 65.1 |
| Claude-instant | 198 | 38.9 | 16.2 |
| Without Claude-instant | 607 | 84.0 | 84.6 |
| All | 805 | 72.9 | 67.8 |

Claude-instant's −22.7 points cost the mean 5.6 points, more than the whole drop of 5.1. On the
other three generators V2 is level with live or above it. With the others unchanged, V2 would have
to catch about 25 % of Claude-instant's polished texts (now 16.2 %) to pass. **So more edited-AI
training text helps this check only if it moves Claude-instant.** Edited AI is still the smallest
AI class (3,163 windows against 12,224), and class weights already count each class-3 window about
twice. More class-3 text adds variety, not weight.

**RAID humans at the 5 % point (6.7 % against 5.0 %) is 15 of 224 texts against a limit of 11.**
Live flags 8. On 224 texts the 95 % interval is about ±2.9 points, so this check is noisy. A
seed or a few texts can decide it either way.

### 17.2 Design

The base is V2's recipe, unchanged:

- base S at its pinned revision, four-class head, learning rate 5e-5
- 2 epochs, batch 32, 512 tokens, balanced class weights
- normaliser version 2
- no contrastive term and no balanced batches

Three things change.

1. **More edited AI, made symmetrically.** Every existing train paper gets a second polish of its
   AI abstract (class 3) and of its human abstract (class 1). The second polish uses a different
   polisher and a different prompt. Polishing both keeps "an LLM polished this" in both classes,
   so the model cannot learn polish = AI. That is what pushed polished humans to 6.7 % in the live
   model.
2. **Human texts V2 wrongly flags, mined and mirrored** (research report item 3). Pre-2022 peS2o
   abstracts that V2 scores above its own 5 % point join training as class 0. Each one gets an AI
   mirror from its title (class 2), a polish of that mirror (class 3) and a polish of the human
   text (class 1). Mining without mirrors would teach "this register is human" and cost recall.
3. **Checkpoint selection weighted towards false positives** (research report item 6). The
   monitor loss counts human windows three times. It is read every quarter epoch, and the lowest
   point is kept beside the last one. This costs almost nothing.

**Left out:**

| Item | Why |
|---|---|
| Contrastive term | Hurt RAID and recall last round (V3). |
| Token masking | Not ablated anywhere. It may hide the surface cues that separate the polished classes. |
| Generator head | No generator label on the live model's data. Not ablated. |
| Partial-AUC loss | Unstable at a 1 % bound with batch 32. |
| Learning-rate sweep | V2 is already at 5e-5. Higher rates risk more over-flagging of formal prose, which is the RAID failure. |
| Length-binned thresholds | RAID's abstracts sit in one length band, so no gain on these checks. |
| Last-layer retraining | Spends a held-out set, and no detection evidence. |

**Claude-instant: this round does not fix it.** The one lever is weak: claude-haiku-5.5 does one
third of the polishes, on the guess that an Anthropic polisher sits closer to Claude-instant's
style. It is cheap (21 points per polish), but the guess is low-confidence. claude-sonnet-4.5 did
not help last round, and it costs 392 points per polish. A direct fix would need Claude-instant or
Claude 2 training text from outside DetectRL. Section 14.3 rules out DetectRL's own files. Poe no
longer serves these models, and I know of no public academic set that has them. Finding one would
be a separate, free search. Any download would need the user's approval.

### 17.3 Data

| Job | Papers | Calls | Classes made | Expected kept |
|---|---|---|---|---|
| Second polish of existing train papers (step 2's 1,000 and stage 1's 600) | 1,600 | 3,200 | 3 and 1 | about 1,340 pairs |
| Mirrors of mined humans: AI abstract from the title, its polish, polish of the human text | up to 600 | up to 1,800 | 2, 3 and 1 (the human itself is 0) | about 600 / 500 / 500 |

Kept means passing step 2's filters: similarity ≥ 0.4 for polishes, and the twin rule (a paper's
polished AI is dropped when its polished human is). The kept rates are last round's: 84 % of pairs
and 99 % of AI abstracts.

**Polishers and prompts.**

- Polishers are step 2's six models only. claude-haiku-5.5 does one third. The other two thirds
  are shared by gpt-5.4-mini, gpt-4o-mini, gemma-4-26b, llama-3.3-70b and llama-4-maverick.
- A second polish never uses the paper's generator or its first polisher.
- Prompts are step 2's four polish prompts (DetectRL's and three rewordings). A paper gets a
  different one from its first polish.
- Mirror abstracts come from the same six models by paper position, with the polisher offset as
  in step 2.
- claude-sonnet-5.5, gpt-5.4 and claude-sonnet-4.5 are left out on cost.
- grok-4.3 and deepseek-v4-flash stay held out for test set B.

**Mining pool.**

- **Which papers:** train-split peS2o papers dated up to 2021-12-31, under stage 1's abstract
  filters (English, 80–350 words, no unseen fields).
- **Field mix:** 60 % arXiv-like fields, because RAID's abstracts are arXiv.
- **Size:** 11,000 papers. 10,000 are scored for mining. 1,000 are held back as a **fresh human
  check**: never trained on, scored only to report false flags.
- **Scoring:** V2 scores the pool on Modal. The scores are fused with V2's own calibration from
  section 16.12.
- **What is mined:** humans at or above V2's 5 % point, highest first, up to 600. If fewer reach
  the point, fewer are mined. Lower-scoring texts are never added to fill the gap.

### 17.4 Keeping evaluation texts out

- **New papers are train-split only.** The split is a hash of the paper id, so calibration-split
  and test-split papers can never be mined. Test set B is built from test-split papers.
- **No paper is used twice.** Every id already in the corpus or among step 2's and stage 1's
  candidates is excluded before drawing.
- **Near-copies are dropped on Modal**, by section 16.9's overlap check, before any Poe call. The
  check runs against:
  - RAID (both halves) and MAGE;
  - all 2,800 DetectRL sources and DetectRL's training files;
  - our own calibration and test windows.

  peS2o holds arXiv papers, so some hits are expected.
- **Second polishes touch only papers that are already in training.**
- **The choosing texts never steer the data.** RAID's flagged humans and the choosing texts are
  not read to pick what to mine. Mining goes by V2's score on peS2o only.
- **Final-test texts and test set B stay untouched until stage 2.**

### 17.5 Candidates and how the choosing part's reuse is handled

**Two training runs, the same data and recipe, seeds 14 and 15.** Each run gives two checkpoints,
the last and the false-positive-selected one. That makes **two candidates**: *R-last* and
*R-sel*.

The choosing part (DetectRL's 1,000 choosing sources and RAID's choose half) has already picked
among about 14 candidates over three rounds: step 2, the blends and the four-class round. Every
new pick on it flatters the winner more. This round handles that in four ways:

1. **Few candidates, named now.** Two candidates, no others, and no variant added after scoring.
2. **Both seeds must pass.** A candidate is eligible only if seed 14 and seed 15 both meet every
   check. A lucky seed cannot carry it. If both candidates qualify, the winner is the one with the
   higher mean edited AI over the two seeds. The weights shipped are seed 14's.
3. **The choosing texts are not used to build data** (section 17.4).
4. **The final stage decides.** It reads DetectRL's 1,800 never-scored final sources and test set
   B once, for the winner only. A choosing-part pass is treated as an upper estimate.

### 17.6 Success rule, fixed now

The rule is unchanged from section 16.4. Each check is read on each seed against the live model as
deployed (2026.12.4, normaliser version 1, cached scores):

1. polished human ≤ 5.0 % at the 1 % point;
2. edited AI (mean of six kinds) ≥ live + 5, with the 95 % interval above 0;
3. unedited AI ≥ live − 3;
4. RAID: AUROC ≥ live − 0.005; AI caught ≥ live − 3; humans ≤ 1 % at the 1 % point and ≤ 5 % at
   the 5 % point, or live's rate if higher;
5. polished AI ≥ live − 3.

If no candidate is eligible, stop: 2026.12.4 stays.

**Reported outside the rule:**

- every generator;
- each candidate against V2, free from cached scores;
- false flags on the 1,000 fresh pool humans at the 1 % and 5 % points;
- how many humans were mined, and their fields.

**I do not propose dropping Claude-instant from check 5.** Excluding it after seeing it fail
would be choosing the rule to fit the result. Weighting a 2023 model less is a product decision
for the user. It would have to be made now, before any scoring, and hold from this round on.

**Final stage, once, for the winner's seed 14 only.** DetectRL's 1,800 final sources and test set
B, against live, under section 14.4's rules plus check 5. Only B's headline numbers are read.

### 17.7 Cost and caps

**Poe, choosing stage.** Points per call are last round's measured rates for these jobs:

| Model | Polish | AI abstract |
|---|---|---|
| claude-haiku-5.5 | 21.4 | 134.2 |
| gpt-5.4-mini | 38.5 | 35.5 |
| llama-3.3-70b | 14.4 | 8.0 |
| llama-4-maverick | 10.0 | 8.3 |
| gemma-4-26b | 8.1 | 7.3 |
| gpt-4o-mini | 6.5 | 5.3 |

With this mix, a polish costs 17.5 points on average and a mirror abstract 33.1.

| Job | Calls | Expected | Worst (+25 %) |
|---|---|---|---|
| Mirrors of up to 600 mined humans (600 abstracts, 1,200 polishes) | 1,800 | 40,800 | 51,000 |
| Second polishes of 1,600 train papers | 3,200 | 55,900 | 69,900 |
| **Total** | **5,000** | **96,700** | **120,900** |

**No pilot is needed:** the rates are measured. The job reads the balance every 24 calls and stops
itself at 115,000 points. Mirrors run first, so if the cap is reached it cuts second polishes, not
the mined texts.

**Modal, choosing stage.** The rates are last round's billed seconds: L4 at $0.000294 a second.
Training cost is scaled by window count: about 31,000 windows against 26,214.

| Job | Expected | Worst |
|---|---|---|
| Upload V2's weights; overlap check and windows for 11,000 pool papers (CPU) | $0.03 | $0.08 |
| Score the pool with V2 (11,000 windows, L4) | $0.04 | $0.08 |
| Version 2 windows for the new texts (CPU) | $0.01 | $0.03 |
| Two training runs, about 1,540 s billed each, monitor read 8 times (L4) | $0.91 | $1.27 |
| Score four checkpoints on the choosing and calibration windows (L4) | $0.26 | $0.45 |
| **Total** | **$1.25** | **$1.91** |

**Final stage** (only if a candidate is eligible; a separate approval):

| Job | Poe expected | Poe cap | Modal expected | Modal worst |
|---|---|---|---|---|
| Test set B: 2,000 calls by grok-4.3 and deepseek-v4-flash | 85,000 | 150,000 | – | – |
| B: back-translation and edits | – | – | $0.40 | $0.80 |
| B: DIPPER on A100 (can be left out) | – | – | $2.50 | $5.00 |
| Final scoring, once: the winner and live, on final A and B | – | – | $0.30 | $0.50 |

**grok-4.3's and deepseek-v4-flash's prices are not measured.** We have never metered them per
call. grok-4.3 used about 1,800 hidden reasoning tokens per text on 2026-12-04. So the B figures
stay section 16.5's estimates. Stage 2 would start with a 40-call probe inside the cap. If the
probe projects past 150,000, it stops and reports before generating the rest.

**Proposed caps.**

| Approval | Poe points | Modal |
|---|---|---|
| **Choosing stage** (this round) | **120,000** (self-stop at 115,000) | **$2.00** |
| **Final stage**, only if a candidate is eligible | **150,000** | **$1.50** without DIPPER, **$4.00** with |

The balance is 339,886 points. After both caps are spent in full, at least 69,886 stay.

### 17.8 What the round can gain, and what it risks

**If a candidate passes**, the shipped model would, on the choosing part:

- flag about 1.5 % of polished human texts instead of 6.7 %;
- catch about 20 more points of edited AI;
- hold unedited AI and RAID.

That is V2's profile with its two failures fixed. Edited-AI variety may add a few points on
polished and back-translated AI from ChatGPT, PaLM and Llama-2.

**My estimate of the chance that a candidate passes all five checks on both seeds: about one in
four.**

- **RAID humans:** mining targets this check directly, but it is noisy at 224 texts.
- **Polished AI:** the risk is that it fails again, because of Claude-instant.

If it fails, the round still gives:

- a measured second seed of V2's recipe;
- the effect of mining on fresh pre-2022 humans;
- a larger, symmetric class-3 set for any later round.

**Risks:**

- **Mining may not move RAID.** Thresholds are re-fit on calibration humans. If mining lowers every
  formal human text alike, the 5 % point drops with them and RAID's rate may stay.
- **Polished humans may rise.** Second polishes double class 1, but the mined mirrors add more AI
  than human polish.
- **Claude-instant may fall further.** More "polish moves text toward human" examples could push
  its polished texts lower, as in V0 and V3.
- **The 5e-5 runs may be unstable.** V2 was not, but a new seed may be. The loss is checked for
  NaN, and a run that diverges counts as failed.
- **More selection pressure on the choosing part.** Two candidates and the both-seeds rule limit
  it, but do not remove it.
- **Test set B's price is unmeasured** until stage 2's probe.

Scope is unchanged: English academic text. Heavy work runs on Modal. New weights go to SSD staging
only, never to the live folders.

### 17.9 Why the round changed: humanised AI text

On 2026-12-24 the user tested the live app on a paper of their own. GPT Astra 6.3 wrote it, and an
LLM then rewrote it with a "sound human, drop the AI patterns" skill. The app flagged 0 of 27
passages. Scored again offline:

- **Live model:** the raw score was positive on 2 of 27 windows, and both stayed below the 1 % point.
- **V2:** positive on 8 of 27, and above 4 on 3.

So V2 leans further towards AI, but it would still call most of the paper human.

**What this paper is, and is not, used for.**

- It is one anecdote that points at a gap. Like the thesis, it is read-only. Nothing from it goes
  into datasets, the SSD corpora, git, Poe, Modal or any API.
- It is not used to choose thresholds or to pick between candidates.
- The user's skill text is not used either. The humanising prompts in section 17.11 are our own.
- **The evidence has to come from our own generated texts.** Stage 0 first measures how big the
  gap is on them.

The round of sections 17.2–17.8 adds more polished text of the kinds we already have. It would not
touch this gap.

### 17.10 What Poe serves (model list read 2026-12-25, free, nothing generated)

**GPT Astra 6.3 is not on Poe.** The list has 197 text models.

- **OpenAI:** the newest is gpt-5.4 (with -mini, -nano and -pro).
- **Newest per vendor:**
  - claude-opus-5.6 and claude-sonnet-5.6
  - gemini-4-hydrogen
  - grok-4.7
  - deepseek-v4.1-flash-1017 and deepseek-v4-pro-0813
  - qwen4-max
  - glm-5.3
  - kimi-k3.1-pro
  - mistral-5-flash
  - minimax-m3

Poe does not list release dates, so "newest" means the highest version listed. The user's own
generator can only be tested through a provider that serves it, such as OpenAI's API or
OpenRouter. That would need another key and a cap of its own. It is not proposed here.

| Role | Models | Why |
|---|---|---|
| **Training writers** (new AI abstracts) | gpt-5.4, claude-sonnet-5.6, qwen4-max, mistral-5-flash | The newest OpenAI model Poe has (nearest to the user's), the newest Claude, and two cheap current ones |
| **Training humanisers** | claude-sonnet-5.6, claude-haiku-5.5, gpt-5.4-mini, gpt-5.4, qwen4-max, mistral-5-flash, llama-3.3-70b | Claude models carry the most weight: the user's rewrite was done by a Claude-based tool |
| **Held out from training, used in the humanised evaluation** | gemini-4-hydrogen, glm-5.3 | Measures transfer to unseen rewriters |
| **Held out for test set B** | grok and deepseek, every version | No model of either family is in training |
| **Left out** | claude-opus-5.6 and the -pro models on cost; kimi-k3.1-pro and mistral-large-4 for hidden reasoning (mistral-large-4 used all its tokens on 2026-12-04) | |

**Test set B moves to grok-4.7 and deepseek-v4.1-flash-1017.** B has not been generated yet, so
using the newest versions costs nothing. It keeps B "current models, never trained on", which is
the reason B exists. Grok and deepseek stay fully out of training. They also stay out of the
humanised choosing texts, so B's models are never seen when a candidate is picked.

### 17.11 The new edit kind: humanised text

An abstract is rewritten under instructions to sound like a human author and to drop the tells of
AI writing. Six prompts are used, all our own. Four are for training. Two are held out and used
**only in evaluation**, so the test measures transfer to unseen prompts, not recall of memorised
ones.

| Id | Use | Prompt (each ends "Output only the abstract.") |
|---|---|---|
| H1 | train | Rewrite this abstract so it reads as if a working researcher wrote it by hand. Vary sentence length, use plain verbs, and cut stock phrases and filler. Keep every claim, number and technical term. |
| H2 | train | Edit this abstract to remove the signs of AI writing: generic openers, words like "crucial", "delve", "novel", "leverage" and "comprehensive", paired adjectives, tidy three-part lists and closing summary sentences. Change nothing else. |
| H3 | train | You are a {field} researcher revising a co-author's draft abstract before submission. Make it sound like your own voice: direct, specific, a little uneven, no marketing tone. Keep the content and length. |
| H4 | train | Make this abstract less polished and more natural. Allow one long sentence and one short one, prefer active voice, drop hedges that add nothing, and do not repeat the same sentence pattern. Keep the meaning. |
| H5 | **held out** | First, silently note which phrases in this abstract sound machine-written. Then rewrite it so none of them remain and it reads like a scientist's own summary of their work. |
| H6 | **held out** | Rewrite this abstract in the plain style of a careful human author: say what was done and found, in concrete words, with British spelling, no buzzwords and no summarising last line. Keep all facts. |

The user's skill wording is not needed. These prompts cover the same kinds of edit: stock phrases,
rhythm, plain verbs, lists and closing lines. A closer copy would only fit one tool, and the test
is meant to measure transfer to prompts the model has not seen.

**Classes.**

- **Humanised AI goes in class 3 (edited AI).** The label says who wrote the content: an AI wrote
  the abstract and an LLM edited it. That is the same reason paraphrased AI is in class 3. The
  accusation, P(class 2) + P(class 3), then counts it as AI. Making it a fifth class would
  need a new head and a new app contract, for no gain in the score.
- **Humanised human goes in class 1 (machine-edited human),** the same rewrite applied to a human
  abstract. Without it the model could learn "humanised = AI" from the rewrite style alone, and
  would then flag authors who run their own draft through such a tool. That is the polished-human
  harm again.
- **The same similarity floor applies on both sides in training (≥ 0.4).** Section 14.3 already
  excludes human text fully rewritten by an LLM. Holding AI text to the same floor keeps "how much
  was rewritten" from being a clue. In evaluation every humanised AI text is kept and its
  similarity reported, and humanised human texts are kept at ≥ 0.4.

### 17.12 Stages

**Stage 0: measure the gap (one approval, done first).**

- **Papers:** 120 test-split peS2o papers, dated up to 2021, under stage 1's filters. They are
  recorded so that test set B and the final humanised set can never draw them. The overlap check
  against every benchmark runs on Modal first.
- **Writers,** 30 papers each: gpt-5.4, claude-sonnet-5.6, gemini-4-hydrogen, qwen4-max.
- **Rewrites:** each AI abstract and its human abstract are humanised with one held-out prompt (H5
  or H6, alternating). Four humanisers share the work equally:
  - claude-sonnet-5.6 and gpt-5.4, which are training humanisers (so this tests an unseen prompt);
  - gemini-4-hydrogen and glm-5.3, which are never in training (an unseen prompt and an unseen
    model).
- **Price probe,** inside the cap: 5 calls each to measure points per call for every model not
  yet measured. That is the new models above, grok-4.7 and deepseek-v4.1-flash-1017. Probe texts
  are thrown away. A model that bills more than three times its estimate (hidden reasoning) is
  dropped from the plan.
- **Scoring:** the live model and V2 score the 120 unhumanised AI, 120 humanised AI and up to 120
  humanised human texts, with their existing calibrations.

**Stage 0 reports:**

- live and V2 catch on humanised against unhumanised AI from the same papers (paired);
- the same, split into seen and unseen humanisers;
- humanised humans flagged.

**Go / stop, fixed now.** Go to stage 1 only if the live model catches at least 15 points fewer
humanised than unhumanised texts from the same papers (paired, with the 95 % interval above 0). If
not, our own data does not reproduce the gap: stop and report. The user's paper is then an
outlier, or our prompts miss what their tool does.

The stage 0 texts then become the **humanised choosing set** for section 17.13's rule. They are
disjoint from training by paper (test split), by prompt (H5 and H6) and, for half of them, by model.

**Stage 1: training and choosing (a second approval, after stage 0).** This is V2's recipe with
two seeds (14 and 15) and the false-positive-weighted checkpoint choice of section 17.2. The data
added to V2's 26,214 windows:

| Job | Papers | Calls | Classes |
|---|---|---|---|
| New AI abstracts by the training writers, on existing train papers | 200 | 200 | 2 |
| Humanised pairs on existing train papers (H1–H4, training humanisers). The 200 papers above use their new abstract | 600 | 1,200 | 3 and 1 |
| Mined humans with mirrors (section 17.3), reduced from 600 | up to 300 | up to 900 | 0, 2, 3 and 1 |

The job runs in that order. A self-stop cuts mining first.

**Kept from section 17:**

- V2's recipe;
- two seeds, both of which must pass;
- the false-positive-weighted checkpoint (free);
- mined humans with mirrors, at half size. It is the only part aimed at V2's RAID failure.

**Dropped:** the 3,200 second polishes. The humanised pairs give the same symmetric class 1 and
class 3 variety, of a kind we lack.

**Stage 2: final, once (a third approval, only if a candidate is eligible).**

- Test set B, by grok-4.7 and deepseek-v4.1-flash-1017. The share each writes is set from the
  stage 0 probe, within the cap.
- A **humanised final set:** 300 of B's AI abstracts and 300 of B's human originals, humanised
  with H5 and H6 by gemini-4-hydrogen and glm-5.3.
- DetectRL's 1,800 final sources.

### 17.13 Success rule, fixed now

The five checks of section 16.4 are unchanged (section 17.6). Two humanised checks are added. Both
are read on the stage 0 choosing set, at the 1 % point:

6. **Humanised AI ≥ live + 10 points,** paired on the same 120 texts, with the 95 % interval above
   0.
7. **Humanised human ≤ 5.0 % flagged.** This is the same limit as polished human. At n ≈ 110 it is
   noisy (about ±4 points), so it guards against large harm only.

A candidate is eligible only if **both seeds** pass all seven checks. Candidates are R-last and
R-sel, and there are no others.

**Reported outside the rule:**

- every generator and humaniser;
- seen against unseen humanisers;
- humanised AI by similarity band;
- the 1,000 fresh pool humans of section 17.3.

**Final stage, for the winner's seed 14 only:**

- section 14.4's rules;
- check 5;
- humanised AI on the final set ≥ live + 10;
- humanised human ≤ 5.0 %.

**Check 5 still fails on Claude-instant**, as section 17.1 showed. I still advise against dropping
Claude-instant from it after seeing it fail. With the rule unchanged, a humanised-text gain may be
found and still not ship. That decision belongs to the user, made before any stage 1 scoring.

### 17.14 Cost and caps

**Points per call.**

- **Measured last round:** gpt-5.4 121 per abstract and 135 per edit; claude-haiku-5.5 21 per edit;
  gpt-5.4-mini 38.5; llama-3.3-70b 14.4; claude-sonnet-5.5 207 per edit.
- **Estimated from Poe's list prices, until the probe:**
  - claude-sonnet-5.6: about 210–235, the same prices as sonnet-5.5;
  - gemini-4-hydrogen: about 86;
  - glm-5.3: about 68;
  - qwen4-max: about 59;
  - mistral-5-flash: about 8;
  - deepseek-v4.1-flash: about 14;
  - grok-4.7: about 78 with no reasoning, about 330 if it reasons like grok-4.3.

  The list-price formula matches the measured non-Anthropic models within about 15 %. Anthropic
  models bill about 1.8 times the formula. Reasoning models are unknown until probed.

| Stage and job | Calls | Poe expected | Modal expected |
|---|---|---|---|
| **0.** Price probe, 7 unmeasured models | 35 | 3,500 | – |
| 0. AI abstracts, four writers | 120 | 15,000 | – |
| 0. Humanised AI and humanised human, four humanisers | 240 | 29,800 | – |
| 0. Overlap check, windows, score live and V2 | – | – | $0.05 |
| **Stage 0 total** | **395** | **48,300** | **$0.05** |
| **1.** New abstracts by training writers | 200 | 18,200 | – |
| 1. Humanised pairs (mean 51.6 per call) | 1,200 | 61,900 | – |
| 1. Mined humans with mirrors | 900 | 20,400 | – |
| 1. Pool overlap check and scoring, windows (CPU and L4) | – | – | $0.08 |
| 1. Two training runs, about 28,600 windows, about 1,430 s billed each | – | – | $0.84 |
| 1. Score four checkpoints | – | – | $0.27 |
| **Stage 1 total** | **2,300** | **100,500** | **$1.19** |
| **2.** Test set B, mostly deepseek, grok's share set by the probe | 2,000 | about 70,000 | – |
| 2. Humanised final set | 600 | 46,000 | – |
| 2. B back-translation and edits; final scoring | – | – | $0.70 |
| 2. DIPPER on A100 (can be left out) | – | – | $2.50 |

**Proposed caps.** Each Poe job reads the balance every 24 calls and stops itself 5 % under its
cap.

| Approval | Poe points | Modal |
|---|---|---|
| **Stage 0, measure the gap** (asked for now) | **60,000** | **$0.15** |
| Stage 1, only if stage 0 says go | **110,000** | **$2.00** |
| Stage 2, only if a candidate is eligible | **150,000** | **$1.50** without DIPPER, **$4.00** with |

The balance is 339,886. All three caps together come to 320,000, which would leave about 19,900.
That is thin. Stage 2's figure will be re-costed from the probe before anyone is asked to approve
it, and it may need fewer B texts or more points. Stage 0 alone leaves at least 279,886.

### 17.15 What this can gain, and what it cannot fix

**Can gain.** Training on an attack is the one defence the literature finds reliable (research
report, part A). Our own numbers agree:

- V2 caught back-translated AI at 32.1 % against live's 11.6 %, once back-translation was in
  training;
- character and word attacks rose 24–40 points.

If stage 0 shows a real gap, a model trained on humanised pairs should close part of it on the
held-out prompts. I would expect 10–30 points of humanised AI at the 1 % point, with polished and
humanised humans still at about 1–2 %. The unseen-humaniser half says how far that carries to
rewriters we did not train on.

**Cannot fix:**

- **GPT Astra 6.3** is not on Poe, so the model that wrote the user's paper is in neither training
  nor tests.
- **Fully rewritten text.** A rewrite that changes most of the wording removes most of what any
  detector reads. Past a point, humanised AI text and human text are the same text. Some
  humanised AI will always pass at a 1 % false-flag point, and the similarity bands will show
  where.
- **New tools will move.** New humanisers, prompts and models keep appearing. The held-out prompts
  measure transfer; they do not guarantee it.
- **Claude-instant** (section 17.1), and with it check 5.
- **The user's paper.** It is not evidence and is not used. Whether this round flags it is not a
  measure of success.

### 17.16 Risks

- **Stage 0 may not reproduce the gap.** Then stage 1 is not proposed. That spends about 48,000
  points to learn it, which is the point of measuring first.
- **Small choosing set.** 120 papers give intervals of about ±9 points on humanised AI. Check 6
  asks for +10 with the interval above 0, which is a real but modest bar.
- **Polished and humanised humans could rise** if the class 1 side does not balance the rewrite
  style. Checks 1 and 7 guard this.
- **Unmeasured prices.** claude-sonnet-5.6 may cost more than sonnet-5.5, and grok-4.7 may bill
  reasoning. The probe runs first, and a costly model is dropped, not paid for.
- **Budget.** The three caps use most of the balance (section 17.14).

### 17.17 Stage 0, fixed before any paid call or scoring

The user approved stage 0 on 2026-12-25: up to 60,000 Poe points and $0.15 on Modal. Stages 1 and 2
are not approved. Code: `pipeline/humanise.py`.

**Papers.** 140 dated test-split peS2o papers (up to 2021), drawn with stage 1's filters and the
same 40 % arXiv-like share:

- **120 for stage 0;**
- **20 for the price probe.** Probe texts are thrown away.

Step 2's and the four-class round's candidates are excluded. The overlap check runs on Modal first.
Every drawn id is recorded in `humanise/papers.parquet`, so test set B can never use one.

**Calls, per paper.**

| Call | Model | Prompt |
|---|---|---|
| AI abstract from the title | writer = WRITERS[pos mod 4]: gpt-5.4, claude-sonnet-5.6, gemini-4-hydrogen, qwen4-max | step 2's three generation prompts |
| Humanise that AI abstract | humaniser = HUMANISERS[(pos + pos div 4) mod 4]: claude-sonnet-5.6, gpt-5.4 (seen in stage 1 training), gemini-4-hydrogen, glm-5.3 (unseen) | H5 for papers 0–15, 32–47, …; H6 for the other blocks of 16 |
| Humanise the human abstract | the same humaniser, prompt and temperature | the same |

Every writer and humaniser pair appears once in each block of 16 papers.

**Model settings.**

- `reasoning_effort: minimal` is sent first. It is dropped only if the model refuses the
  parameter.
- `max_tokens` is 3,500.
- The temperature is 0.7 or 1.0, by a hash of the paper id.

**Probe first.** Each unmeasured model gets 5 calls:

- claude-sonnet-5.6, gemini-4-hydrogen, qwen4-max and mistral-5-flash: 3 abstracts and 2
  humanisings each;
- glm-5.3: 5 humanisings;
- grok-4.7 and deepseek-v4.1-flash-1017: 5 abstracts each, only to price stage 2.

**A model is dropped if it bills more than 3 times its estimate (section 17.14) or fails 3 of its 5
calls.** A dropped writer's papers go to the other writers. A dropped humaniser's place goes to the
other humaniser of its group: seen to seen, unseen to unseen. The plan is rebuilt after the probe,
before the main run.

**Spend.** The balance is read before the probe, after every chunk of 24 calls and after each
probe model. The job stops itself at 57,000 points spent, 5 % under the approved 60,000.

**Texts kept for evaluation.**

- Every humanised AI text with at least 40 words and no refusal. Its similarity to the source is
  reported.
- Humanised human texts at similarity ≥ 0.4 (section 17.11).
- The original human abstracts.

**Scoring on Modal.** Three jobs, each with its hard ceiling:

1. The overlap check: CPU, timeout 3 minutes, ceiling $0.016.
2. Tokens for the new windows (`prepare-fix`): CPU, 3 minutes, $0.016.
3. One L4 container that scores the live model and V2: timeout 3 minutes, start-up limit 2
   minutes, ceiling $0.088.

The ceilings add up to $0.12, under the $0.15 cap. Before scoring, V2's weights are copied from SSD
staging to the Modal volume. The volume is deleted afterwards.

| Model | Windows | Thresholds |
|---|---|---|
| Live model (A) | version 1 | its own, as deployed |
| V2 | version 2 | its own calibration, with the polished-human limit |
| A on version 2 windows (information only) | version 2 | A's |

A text's score is the mean over its windows. Flagged means at or above the model's own 1 % point.

**Go / stop (section 17.12, unchanged).** Go only if, on papers that have both texts, the live
model catches at least 15 points fewer humanised than unhumanised AI abstracts, and the 95 %
interval of that gap (resampling papers, 2,000 times) lies above 0. Coded as `humanise.go`.

**Reported:**

- the gap for A and V2, by writer, by humaniser (seen and unseen), by prompt and by similarity band;
- how much each humaniser changed the text;
- humanised and original humans flagged at the 1 % and 5 % points;
- the measured prices, with stages 1 and 2 re-costed from them.

Nothing from the user's paper or their skill is used anywhere.

### 17.18 Probe result, and stage 0 resized to fit the cap

The probe (2026-12-25) cost **21,034 points**, against the 3,500 estimated. The balance before the
probe was 340,186. Points per call, read from the balance after each model's 5 calls:

| Model | Per call | Estimate | Calls ok | Outcome |
|---|---|---|---|---|
| claude-sonnet-5.6 | 263 | 222 | 4 of 5 (one safety-filter refusal) | kept |
| qwen4-max | 146 | 59 | 5 | kept (2.5 times the estimate, under the limit of 3) |
| mistral-5-flash | 18 | 8 | 5 | kept (stage 1 only) |
| deepseek-v4.1-flash-1017 | 37 | 14 | 5 | prices test set B |
| gemini-4-hydrogen | 867 | 86 | 4 of 5 (one moderation block) | **dropped**: about 10 times the estimate |
| glm-5.3 | 2,699 | 68 | 1 of 5 (four cut off at the length limit) | **dropped** |
| grok-4.7 | 2,562 | 78 | 5 | **dropped** from B as planned; it bills 1,100–5,300 tokens of output a call |

The list-price formula held only for models that do not reason. Even with `reasoning_effort:
minimal`, gemini-4-hydrogen, glm-5.3 and grok-4.7 bill hidden reasoning.

**What the drops change, by the rule of section 17.17:**

- **Writers:** gemini-4-hydrogen's papers go to gpt-5.4, claude-sonnet-5.6 and qwen4-max.
- **Unseen humanisers:** both are dropped, so their places go to the seen ones. **Stage 0 can no
  longer measure transfer to an unseen humaniser.** It still measures transfer to unseen prompts
  (H5, H6). A cheap unseen humaniser would need its own probe. Stage 1's plan must say which one.

**Resized before any text is generated.** At the measured prices, 120 papers would cost about
69,000 points, but 35,966 are left under the self-stop at 57,000. So stage 0 uses the **first 48
of the 120 recorded papers**:

- 16 per writer;
- 24 per humaniser;
- H5 and H6 alternate in blocks of 8, so each prompt gets 24.

The expected cost is about 27,600 points (worst about 34,500), under the self-stop. The other 72
papers stay recorded and are never used by test set B. On 48 papers the gap's 95 % interval is
about ±12–14 points. The go / stop rule is unchanged.

### 17.19 Stage 0 result: the gap is real on our own texts (GO)

Full tables: `research/data/reports/humanise_stage0.md`. 48 test-split papers, held-out prompts H5
and H6, seen humanisers only (section 17.18). Flagged means at each model's own 1 % point.

**Go / stop: GO.** On the same 48 papers the live model catches:

- 62.5 % of the unhumanised AI abstracts;
- 33.3 % after humanising.

That is a gap of **29.2 points (95 % interval 12.5 to 45.8)**. The rule asks for at least 15 with
the interval above 0.

| | Live: unhumanised | Live: humanised | Live gap | V2: unhumanised | V2: humanised | V2 gap |
|---|---|---|---|---|---|---|
| All (48) | 62.5 | 33.3 | 29.2 (12.5 to 45.8) | 79.2 | 62.5 | 16.7 (6.2 to 29.2) |
| Writer gpt-5.4 (16) | 100.0 | 43.8 | 56.2 | 100.0 | 87.5 | 12.5 |
| Writer claude-sonnet-5.6 (16) | 50.0 | 31.2 | 18.8 | 87.5 | 68.8 | 18.8 |
| Writer qwen4-max (16) | 37.5 | 25.0 | 12.5 | 50.0 | 31.2 | 18.8 |
| Humaniser claude-sonnet-5.6 (24) | 62.5 | 25.0 | 37.5 | 83.3 | 62.5 | 20.8 |
| Humaniser gpt-5.4 (24) | 62.5 | 41.7 | 20.8 | 75.0 | 62.5 | 12.5 |
| Prompt H5 (24) | 62.5 | 50.0 | 12.5 | 75.0 | 66.7 | 8.3 |
| Prompt H6 (24) | 62.5 | 16.7 | 45.8 | 83.3 | 58.3 | 25.0 |

**What it shows:**

- **Humanising costs the live model about 29 points.** Claude's rewrites cost it more (37.5) than
  gpt-5.4's (20.8). H6 (plain style, British spelling, no summarising last line) is far stronger
  than H5.
- **The newest writers are a gap on their own.** Before any humanising, the live model catches only
  50 % of claude-sonnet-5.6's abstracts and 37.5 % of qwen4-max's.
- **V2 already holds up better.** It catches 62.5 % of humanised text against live's 33.3 %,
  without ever having trained on humanised text. That is the effect of the four-class training
  data. V2 would pass check 6 (≥ live + 10) on this set, but it still fails checks 4 and 5
  (section 17.1).
- **The intervals are wide.** With 16–24 papers per group, the by-writer and by-prompt intervals
  span ±20–40 points. Only the overall numbers are firm.

**How much the humanisers changed the text** (similarity to the source; 1 = unchanged):

| Humaniser | Humanised AI: median | Below 0.4 | Humanised human: median | Below 0.4 (left out) |
|---|---|---|---|---|
| claude-sonnet-5.6 | 0.48 | 3 of 24 | 0.44 | 4 of 24 |
| gpt-5.4 | 0.60 | 9 of 24 | 0.43 | 10 of 24 |

These are heavy rewrites, much heavier than a polish. The live model's gap is largest at
similarity 0.4–0.8 (30–37 points). Texts below 0.4 are caught more often, on small counts.

**Humanised humans are not falsely flagged.**

| | Live | V2 |
|---|---|---|
| Humanised human, 1 % point (n 34) | 0.0 % | 0.0 % |
| Humanised human, 5 % point | 8.8 % | 2.9 % |
| The same papers' original abstracts, 1 % point (n 48) | 2.1 % | 0.0 % |

**Spend.**

- **Poe: 49,988 points** of the 60,000 approved. The probe cost 21,034 and the run 28,954.
  - Balance: 340,186 before, **290,198** after.
  - 144 calls, 0 failures.
- **Modal: about $0.03** of the $0.15 approved:
  - overlap check: $0.006;
  - tokens: $0.004;
  - scoring the live model and V2: $0.018.

  These are estimated from billed seconds. The Modal volume is deleted and nothing is left running.

**Measured prices, points per call:**

| Model | Abstract | Humanise |
|---|---|---|
| claude-sonnet-5.6 | 390 | 249 |
| qwen4-max | 161 | – |
| gpt-5.4 | 119 | 131 |
| deepseek-v4.1-flash-1017 | 37 | – |
| mistral-5-flash | 18 (probe) | 18 (probe) |

claude-haiku-5.5, gpt-5.4-mini and llama-3.3-70b keep last round's measured rates.

### 17.20 Stages 1 and 2, re-costed from measured prices (not approved)

**Stage 1 changes:**

- **The choosing set is completed to 120 papers.** The 72 papers already recorded are generated
  the same way. Half are humanised by a cheap **unseen** humaniser, so the unseen measurement lost
  in section 17.18 comes back. Its candidates are gemini-3.5-flash-lite, glm-5.3-flash and
  gpt-5.4-nano. The cheapest that passes a 5-call probe is used.
- **claude-sonnet-5.6 is dropped as a training writer** (390 points per abstract).
- **Humanised pairs drop from 600 to 500 papers.**
- **Mining stays last,** so the self-stop cuts it first.

| Stage 1 job | Calls | Expected points |
|---|---|---|
| Probe 3 cheap unseen humaniser candidates | 15 | 1,000 |
| Complete the choosing set: 72 papers, 3 writers, half seen and half unseen humanisers | 216 | 31,600 |
| New AI abstracts: gpt-5.4 35 %, qwen4-max 35 %, mistral-5-flash 30 % (mean 104) | 200 | 20,700 |
| Humanised pairs, H1–H4, 500 papers (mean 53 per call) | 1,000 | 53,300 |
| Mined humans with mirrors, up to 300 | 900 | 20,400 |
| **Total** | **2,331** | **127,000** |

The humanised-pair mean of 53 points a call comes from this mix:

| Humaniser | Share |
|---|---|
| claude-haiku-5.5 | 35 % |
| gpt-5.4-mini | 25 % |
| qwen4-max | 10 % |
| mistral-5-flash | 10 % |
| claude-sonnet-5.6 | 5 % |
| gpt-5.4 | 5 % |
| llama-3.3-70b | 5 % |

Modal for stage 1 is unchanged: expected $1.19.

**Stage 2:**

| Stage 2 job | Calls | Expected points |
|---|---|---|
| Test set B, by deepseek-v4.1-flash-1017 alone (37 per call) | 2,000 | 74,800 |
| Humanised final set, 300 + 300, held-out prompts, seen and unseen humanisers | 600 | 60,000 |
| **Total** | **2,600** | **134,800** |

grok-4.7 is out (2,562 points per call), so **B now has one held-out vendor, not two**. A second
cheap held-out vendor would need a probe, so it stays an open question for stage 2.

| Approval | Poe points | Modal |
|---|---|---|
| Stage 1 | **135,000** (expected 127,000; self-stop 128,250) | **$2.00** (expected $1.19) |
| Stage 2, only if a candidate passes | **150,000** (expected 134,800) | **$1.50** without DIPPER, **$4.00** with |

**The budget is thin.** The balance is 290,198, and both caps together come to 285,000. Spending
the expected amounts would leave about 28,000.

**A cheaper stage 1:** skip completing the choosing set (−31,600, so cap 100,000). Check 6 would
then rest on the 48 stage 0 papers, with intervals of ±13–16 points. I recommend the full version:
check 6 is the point of this round, and 48 papers is thin for it.

The rule of section 17.13 stands. With check 5 unchanged, Claude-instant may still block a
candidate (section 17.1).

### 17.21 Stage 1, fixed before any paid call or scoring

The user approved stage 1 on 2026-12-26: "Merge, approve stage 1 at 135,000 points and $2.00".
Stage 2 is not approved. Code: `pipeline/humanise1.py`; the checkpoint choice is in
`pipeline/finetune.py`.

**Claude-instant stays in check 5.** The user was asked whether to take it out and did not answer.
So the rule of sections 17.6 and 17.13 stands unchanged. Any change has to arrive before the first
candidate is scored; once scoring starts, the rule is frozen for this round. The report gives check
5 both ways, with and without Claude-instant, outside the rule.

**Two corrections to section 17.20, made before any call:**

- **The humaniser shares added up to 95 %**, which gives 475 papers, not 500. The missing 5 % goes
  to claude-haiku-5.5, which makes it 40 % (200 papers). It is the cheap Claude model, and Claude
  models carry the most weight in this round (section 17.10).
- **Too few dated arXiv-like train papers** exist for a 60 % share of the mining pool. Other fields
  fill the gap: the pool is 12,649 papers before the overlap check, 42 % arXiv-like.

**Poe jobs, in this order.** The balance is read after every one-model chunk of 24 calls, and the
job stops itself at 128,250 points (5 % under 135,000). Expected cost: about 127,000.

1. **Probe** of three cheap unseen-humaniser candidates: gemini-3.5-flash-lite, glm-5.3-flash and
   gpt-5.4-nano. Each gets 5 calls of H5 on stage 0's probe papers, and the texts are thrown away.
   A model passes with at least 4 of 5 calls ok and at most 60 points a call. **The cheapest that
   passes is the unseen humaniser.** If none passes, the seen humanisers take its place and there
   is again no unseen measurement.
2. **The choosing set is completed** with stage 0's other 72 papers (test split, positions 48–119).
   The rules are stage 0's:
   - **writers:** gpt-5.4, claude-sonnet-5.6 and qwen4-max, by position;
   - **prompts:** H5 and H6, in blocks of 8;
   - **humanisers:** by position, half claude-sonnet-5.6 or gpt-5.4 (seen) and half the unseen
     humaniser.
3. **200 new AI abstracts** on existing train papers from step 2 and the four-class round:
   gpt-5.4 70, qwen4-max 70, mistral-5-flash 60.
4. **Humanised pairs on 500 train papers** (the first 200 use their new abstract, the rest their
   existing one). A paper's AI and human abstracts get the same humaniser, prompt (H1–H4, by a hash
   of the paper) and temperature. Humanisers:

   | claude-haiku-5.5 | gpt-5.4-mini | qwen4-max | mistral-5-flash | claude-sonnet-5.6 | gpt-5.4 | llama-3.3-70b |
   |---|---|---|---|---|---|---|
   | 200 | 125 | 50 | 50 | 25 | 25 | 25 |

5. **Mirrors of the mined humans**, last, so the self-stop cuts them first. Each mined human gets
   an AI abstract from its title (class 2), a polish of that (class 3) and a polish of the human
   text (class 1). The models and prompts are step 2's, as in section 17.3.

**Mining** (section 17.3, at half size).

- **Pool:** the pool's papers that pass the overlap check of section 17.4, on Modal. The last
  1,000 are the **fresh human check**: never trained on, only scored. The rest are mined.
- **Scoring:** V2 scores the mining papers on Modal (version 2 windows). The scores are fused with
  V2's own calibration, and the threshold has the polished-calibration limit.
- **What is mined:** humans at or above V2's 5 % point, highest first, up to 300. Fewer are mined if
  fewer reach the point.

**Training data (`fc4h`).** This is V2's training set (`fc4`, 26,214 windows) plus the new texts,
as version 2 windows:

| Text | Class |
|---|---|
| Mined humans | 0 |
| Humanised human abstracts | 1 |
| Polished mined humans | 1 |
| New AI abstracts | 2 |
| Mirror AI abstracts | 2 |
| Humanised AI abstracts | 3 |
| Polished mirrors | 3 |

Training keeps an edit only at similarity ≥ 0.4, and only with its twin (the same paper's edit on
the other side). The monitor set is V2's.

**Two runs.** Both use V2's recipe: learning rate 5e-5, four classes, 2 epochs, batch 32. Seeds are
14 and 15. V2 itself was seed 14, so H14 differs from V2 only by the new data.

**The false-positive-weighted checkpoint (section 17.2).** The monitor is read every quarter epoch,
8 times per run. Its loss is the cross-entropy of AI-or-not on the accusation score, with every
human window counted 3 times. The checkpoint with the lowest loss is kept as R-sel, beside the last
one, R-last. If the lowest is the last read, R-sel and R-last are the same weights.

**Candidates, named now; no others are added after scoring.**

| | Seed 14 | Seed 15 |
|---|---|---|
| R-last | H14 | H15 |
| R-sel | H14sel | H15sel |

**The rule (sections 17.6 and 17.13, unchanged).** All seven checks are read on each seed:

1. polished human ≤ 5.0 % at the 1 % point;
2. edited AI (mean of six kinds) ≥ live + 5, with the 95 % interval above 0;
3. unedited AI ≥ live − 3;
4. RAID: AUROC ≥ live − 0.005; AI caught ≥ live − 3; humans ≤ 1 % at the 1 % point and ≤ 5 % at
   the 5 % point, or live's rate if higher;
5. polished AI ≥ live − 3, **with Claude-instant**;
6. humanised AI ≥ live + 10, paired by paper, with the 95 % interval above 0;
7. humanised human ≤ 5.0 % at the 1 % point.

Checks 6 and 7 are read on the humanised choosing set: 120 test-split papers, stage 0's 48 and the
72 above. They use stage 0's filters: every humanised AI text is kept, and humanised human text
only at similarity ≥ 0.4.

- **Live** is 2026.12.4 as deployed: version 1 windows and its own thresholds.
- **Candidates** use version 2 windows and their own calibration, with the polished-calibration
  limit.

A candidate is eligible only if **both seeds pass all seven checks**. If both are eligible, the
winner has the higher mean edited AI over the two seeds. Its seed 14 weights are the ones that
would ship, after stage 2. If none is eligible, 2026.12.4 stays.

**Reported outside the rule:**

- check 5 without Claude-instant;
- humanised AI by writer, humaniser, seen against unseen, prompt and similarity band;
- humanised human by humaniser;
- the 1,000 fresh pool humans at the 1 % and 5 % points;
- how many humans were mined, and their fields;
- every generator, V2, and Av2.

**Modal, $2.00 at most.** Each job checks its hard ceiling (timeout plus start-up, at the billed
rate) against what is left of the cap before it starts. Spend is logged in
`humanise1/modal_spend.jsonl`.

| Job | Expected |
|---|---|
| Overlap check of the pool (CPU) | $0.01 |
| Tokens and V2 scores for the pool (CPU and L4) | $0.03 |
| Two training runs (about 29,500 windows, about 1,300 s billed each) | $0.80 |
| Tokens for the choosing parts, twice (CPU) | $0.02 |
| Four candidates scored on the choosing parts; live, V2, Av2 and the candidates on the humanised set and the fresh humans (L4) | $0.30 |
| **Total** | **$1.16** |

**Before scoring,** the lead session is told that generation and training are done, so the user
gets one last chance on the Claude-instant question. Weights go only to SSD staging, never to the
live folders. Only the seed 14 candidates (H14 and H14sel) are fetched. Final-test texts and test
set B stay untouched.

### 17.22 Stage 1 result: no candidate eligible, 2026.12.4 stays

Full tables: `research/data/reports/humanise_stage1.md`. The rule was scored as committed in
section 17.21, with Claude-instant inside check 5. The user did not answer the Claude-instant
question before scoring started.

**Result.**

- **H15 (seed 15) passes all seven checks.**
- **H14 (seed 14) fails two:**
  - RAID humans at the 5 % point: 5.4 % (12 of 224 texts) against a limit of 5.0 %;
  - polished AI: 65.3 against a floor of 69.9.

The rule needs both seeds, so **no candidate is eligible** and 2026.12.4 stays. Stage 2 is not
proposed.

**Claude-instant does not decide it.** Without Claude-instant, H14's polished AI is 80.1 against a
floor of 81.0 (live 84.0 − 3), so it still fails. H14 also fails the RAID check either way.

**R-sel was the same as R-last.** In both runs the lowest weighted monitor loss came at the last
read, so the "two candidates" were one set of weights per seed. In effect the round tested one
candidate, not two.

| | Live | H14 | H15 | V2 |
|---|---|---|---|---|
| Polished human, 1 % point (≤ 5.0) | 6.7 | 1.8 | 2.3 | 1.5 |
| Edited AI, mean of six kinds (≥ live + 5) | 46.4 | 62.1 | 68.9 | 67.0 |
| Unedited AI (≥ live − 3) | 82.3 | 82.7 | 82.5 | 81.1 |
| Polished AI (≥ live − 3) | 72.9 | **65.3** | 71.1 | 67.8 |
| Polished AI without Claude-instant (outside the rule) | 84.0 | 80.1 | 86.0 | 84.7 |
| RAID AUROC | 0.9847 | 0.9841 | 0.9835 | 0.9852 |
| RAID AI caught | 85.0 | 87.4 | 87.2 | 85.6 |
| RAID humans, 1 % point | 0.4 | 0.4 | 0.9 | 0.4 |
| RAID humans, 5 % point (≤ 5.0) | 3.6 | **5.4** | 4.9 | 6.7 |
| **Humanised AI** (n 120; ≥ live + 10, interval above 0) | 38.3 | 71.7 | 77.5 | 63.3 |
| Gain on live, 95 % interval | – | +23.3 to +43.3 | +29.2 to +49.2 | +14.2 to +35.8 |
| Humanised human, 1 % point (n 76; ≤ 5.0) | 3.9 | 1.3 | 0.0 | 1.3 |
| Fresh pool humans, 1 % / 5 % point (n 1,000) | 0.3 / 2.0 | 0.3 / 0.9 | 0.3 / 0.8 | 0.4 / 1.0 |

**What improved.**

- **Humanised AI roughly doubles.** It goes from 38.3 % on live to 72–78 %, on prompts the model
  never trained on. The gain holds on gpt-5.4-nano, the humaniser never in training: 58.3 % on live
  against 77.8 % on both seeds. It also holds for H6, the strongest prompt: 19.6 % against 68–70 %.
- **Humanised AI is 8–14 points above V2,** so the humanised training data adds to what the
  four-class data already gave.
- **No harm to humans** on our own texts: humanised human is 0–1.3 % (live 3.9 %), and fresh pre-2022
  humans 0.3 % at the 1 % point.
- **Back-translated AI:** 23.7 / 35.0 against live's 11.6.
- **Polished human:** 1.8 / 2.3 against 6.7.

**What got worse, or did not move.**

- **Polished AI on seed 14:** 65.3, 7.6 points under live. Seed 15 is 1.8 points under. Without
  Claude-instant, seed 14 is still 3.9 points under live.
- **RAID humans at the 5 % point** rise from 3.6 % to 4.9–5.4 % (11–12 of 224, against live's 8).
  The 108 mined humans did not bring it down: V2 itself is at 6.7 %.
- **The seeds differ a lot:** 5.8 points on polished AI and 6.8 on edited AI between two runs of
  the same data. A check decided by one or two texts out of 224 sits inside that spread.
- **Humanised text from qwen4-max's abstracts stays the hardest:** 57.5–60 % caught (live 30.0),
  against 90–92.5 % for gpt-5.4's.

**What the smaller data means.**

- **Mining:** 108 humans were mined, not up to 300, because only 108 of 10,000 reached V2's 5 %
  point. Mining was the only part aimed at RAID's humans, and it was a third of the plan.
- **Humanised pairs:** 341 were kept, not 500. 159 were dropped by the 0.4 similarity floor and the
  twin rule.
- **Training data:** 1,284 windows were added to V2's 26,214, about 5 %.

So this round tests a light dose. The large humanised-AI gain came from 682 humanised texts (341
pairs). The checks that failed (polished AI and RAID humans) are not ones the new data targeted
directly.

**Spend.**

- **Poe: 124,876 points** of the 135,000 approved. That is 2,664 for the probe and 122,212 for
  1,738 calls. 17 calls failed: safety refusals, texts cut off at length, and one stream error.
  - The balance went from 290,498 before to **165,622** after.
  - The start was 300 above section 17.19's after-figure of 290,198, so the balance rose by 300
    between the two rounds.
- **Modal: about $1.05** of the $2.00 approved, estimated from billed seconds:
  - two training runs: $0.80;
  - scoring: $0.17;
  - pool and tokens: $0.09.

  The volume is deleted, and no app is left running.

**Measured prices this round, points per call:**

| Model | Humanise | Abstract | Polish |
|---|---|---|---|
| claude-sonnet-5.6 | 251–294 | 395 | – |
| qwen4-max | 180 | 155–166 | – |
| gpt-5.4 | 146–150 | 116–129 | – |
| gpt-5.4-mini | 38.4 | 32.7 | 31.7 |
| claude-haiku-5.5 | 30.7 | 150 | 17.4 |
| mistral-5-flash | 25.4 | 19.4 | – |
| gpt-5.4-nano | 14.0 | – | – |
| llama-3.3-70b | 14.1 | 7.0 | 12.1 |

**Weights.** H14 and H15 are on SSD staging, in
`datasets/staging_models/humanise1-20261226/models/`, with their training logs. Section 17.21
named only seed 14 for fetching. H15 was kept as well, so the passing seed is not lost; nothing is
in the live folders.

One H15 file needed fixing. H15 was fetched twice. In the second fetch, the main H15 weights file
did not match the scores in this report. On 24 windows (12 humanised, 12 fresh human), scored on
the Mac in fp32, its logits differed from the saved scores by a median of 0.057 and up to 0.753.
The copy from the first fetch, saved as `H15/sel`, matched with a median of 0.002 and a maximum
of 0.018. H14 matched with a median of 0.004 and a maximum of 0.010. Both of those are bf16
rounding. The first-fetch copy is now H15's only weights file, so the staged H15 is the model that
was scored. The mismatched file was deleted. The Modal volume had already been deleted, so the
cause can't be checked. The scores and checks in this section are unaffected: they were computed on
Modal before either fetch.

**Open, for the user.**

The rule as fixed says 2026.12.4 stays. Three ways forward that would each need a decision and an
approval:

- **A third seed** is not in the rule. Adding one now, after seeing the result, would be choosing
  the rule to fit the result.
- **A new round** with the RAID and polished-AI checks targeted more directly.
- **Shipping H15 alone** would go against the rule's both-seeds condition. It would have to be the
  user's explicit decision, before any final-test text is read.

Final-test texts and test set B are untouched.

### 17.23 Plan: three fresh seeds of the stage 1 recipe (not run, needs spend approval)

Stage 1 split on seeds. H15 passed all seven checks, and H14 failed two. The seeds trained on
the same data with the same recipe, yet they differ by 5.8 points on polished AI (65.3 against
71.1) on the same 805 texts. That gap comes from the model, not from sampling: at n 805 a rate
near 68 % has a standard error of about 1.6 points. This round asks one question: **is the
stage 1 recipe good on average, or did seed 15 get lucky?** Nothing in it is paid until the user
approves the figures in section 17.23.6.

#### 17.23.1 What runs

- **Data unchanged.** The data is `fc4h` exactly as in stage 1 (27,498 windows): the same mined
  humans, humanised pairs and recipe (`humanise1.RECIPE`).
- **Three new seeds, named now:** 16, 17 and 18. The models are **H16, H17 and H18**.
- **One candidate per seed: the last checkpoint.** R-sel picked the last step on both stage 1
  seeds, so it added nothing, and it is dropped. With fewer candidates, less is picked on the
  choosing set.
- **No new Poe text.** The choosing set stays stage 1's: DetectRL's choosing sources, RAID's choose
  half, and the 120 + 76 humanised texts. The one exception is the wider RAID human set in
  section 17.23.3, which costs no Poe points.

#### 17.23.2 The rule, fixed before any training or scoring

**Recommendation: option (a), three fresh seeds only, with H14 and H15 left out of the verdict.**

- **Why not all five seeds (option b).** H14's and H15's results are known: H15's pass pulls the
  mean up and H14's fail pulls it down. A rule that counts them is a rule written after seeing
  them, so it cannot be shown to be unfitted. Three fresh seeds give a test whose outcome is
  unknown when the rule is fixed. The cost is the same either way, since both options train
  three new runs.
- **H14 and H15 are reported outside the rule.** The report gives their rows, the five-seed mean
  and the five-seed spread.

The rule has three parts. All three must hold, or nothing ships.

**1. The mean of H16, H17 and H18 passes the seven checks** of sections 17.6 and 17.13, unchanged:

1. polished human ≤ 5.0 % at the 1 % point;
2. edited AI ≥ live + 5, with the 95 % interval above 0;
3. unedited AI ≥ live − 3;
4. RAID: AUROC ≥ live − 0.005; AI caught ≥ live − 3; humans ≤ 1 % at the 1 % point and ≤ 5 % at
   the 5 % point, or live's rate if higher;
5. polished AI ≥ live − 3, with Claude-instant inside;
6. humanised AI ≥ live + 10, paired, with the 95 % interval above 0;
7. humanised human ≤ 5.0 % at the 1 % point.

How the mean is read:

- **Rates and AUROC:** each check's number is the plain mean of the three seeds' numbers.
- **Intervals in checks 2 and 6:** the interval is on the mean gain, from a bootstrap over texts.
  All seeds score the same texts, so each resample draws texts once and averages the three seeds'
  results on them.
- **Claude-instant stays inside check 5,** as it was in stage 1. Changing it now, after seeing
  stage 1, would be fitting the rule. Check 5 without Claude-instant is reported outside the rule.

**2. Worst-seed limit: no single seed is far off.** Each of H16, H17 and H18 must meet every
check with a margin added. Without this, a pass on the mean could hide one bad model.

| Check | Strict rule | Worst-seed limit |
|---|---|---|
| 1 polished human | ≤ 5.0 % | ≤ 7.0 % |
| 2 edited AI | ≥ live + 5 | ≥ live + 3 |
| 3 unedited AI | ≥ live − 3 | ≥ live − 5 |
| 4 RAID AUROC | ≥ live − 0.005 | ≥ live − 0.008 |
| 4 RAID AI caught | ≥ live − 3 | ≥ live − 5 |
| 4 RAID humans at the 1 % point | ≤ 1 % or live | ≤ 2 % or live + 1 |
| 4 RAID humans at the 5 % point | ≤ 5 % or live | ≤ 7 % or live + 2 |
| 5 polished AI | ≥ live − 3 | ≥ live − 6 |
| 6 humanised AI | ≥ live + 10 | ≥ live + 5 |
| 7 humanised human | ≤ 5.0 % | ≤ 7.0 % |

The worst-seed limit has no interval conditions.

**3. The shipped model passes all seven strict checks on its own.** The app runs one model on
a laptop, so the round ships one seed, not the mean. The pick is fixed now:

- Only seeds that pass all seven strict checks alone can ship.
- If more than one can, the one whose edited AI is closest to the three-seed mean ships. Ties go
  to the lower seed number.
- If none can, nothing ships, even when the mean passes.

The pick goes by closeness to the mean, not by the highest score. The highest score on the
choosing set is the one it flatters most. The final stage then decides, as before.

**An ensemble of the three seeds is not proposed.** It would run three ModernBERT-base passes
for every window, about three times the laptop time and about 1.8 GB of weights instead of
0.6 GB. If the user wants it costed, a timing run on the Mac costs nothing; no Modal spend would
be needed.

**Reported outside the rule:**

- all five seeds, their mean and their spread, per check;
- check 5 without Claude-instant (mean and per seed);
- RAID humans on stage 1's 224-text set (section 17.23.3);
- every generator and humaniser, and the 1,000 fresh pool humans;
- each seed against V2.

#### 17.23.3 Measure the seed spread first? Widen the choosing set?

**No separate spread run.** The three new seeds are the spread measurement. A cheaper
"measure first" step would still have to train seeds, so it would cost the same and add a round.
The report gives the per-check spread over all five seeds.

**RAID humans: yes, widen, from data already on the SSD, at no Poe cost.**

- **The problem.** At the 5 % point, H14's fail was 12 flagged of 224 against a limit of 11.2,
  so one text decided it. At n 224 the standard error is about 1.5 points.
- **What is on the SSD.** The cached RAID file `partial-train/0000.parquet` (all abstracts) holds
  5,709 human rows from 519 abstract sources in our test base split. These are the only RAID
  abstracts our training never saw (section 13). Each source has one clean text and ten attacked
  ones.
- **What the choosing part would get.** By the existing hash of `raid:<source_id>` (section 13's
  `holdout.assign`), **264 of those sources, 2,904 rows** fall in the choose half. That is about
  13 times today's 224. The rows are not independent, since each source gives 11 rows, but there
  are 264 sources against today's roughly 112 clean ones.
- **The final half stays unread.** Final-half sources get their part from the same hash and are
  not loaded.
- **Check 4's human rates move to the wider set,** fixed now, for every model, with live's rate
  read on the same set. The 224-text figures are reported outside the rule.
- **Not fitted to stage 1.** The widening was motivated by stage 1's noise, but it can move any
  model either way. It is fixed before any number on the wider set exists.
- **Checks before scoring:** pipeline.exclude, the leak index, and a check that every widened row
  is in the choose half.

**Polished AI: no free widening.** Polished AI comes from DetectRL's choosing sources (805 texts).
Our own polished AI (`step2/texts.parquet`, 861 texts) is all train split. The rest of DetectRL's
polished AI is either outside the academic scope or in the final half. In any case the 5.8-point
gap is model variance on the same texts, and more texts would not shrink it. Only averaging over
seeds does, which is what this round does.

#### 17.23.4 Keep the data, or strengthen the dose?

**Keep the data as it is (recommended).** The question is whether the recipe holds across seeds.
Changing the data as well would test data and seeds together, and the result would answer
neither question.

**Optional part B, a stronger dose, costed but not recommended now:**

| Job | Calls | Expected points |
|---|---|---|
| 200 more humanised pairs (2 humanisers each, mean 53) | 400 | 21,200 |
| Up to 200 more mined humans with mirrors (68 per human, as in stage 1) | 600 | 13,600 |
| **Total** | **1,000** | **34,800**; cap 40,000 |

Why not now:

- **The pool is the limit.** Stage 1 mined only 108 humans from 10,000 pool papers. 200 more
  would need roughly 20,000 more peS2o papers, and stage 1 already had to fill the arXiv-like
  share from other fields. Whether enough remain is not checked.
- **It would block stage 2.** The Poe balance is 165,622. Stage 2's cap is 150,000 (expected
  134,800). Part B at its expected cost would leave 130,822, below stage 2's expected cost, so
  stage 2 would need a top-up or a smaller test set B.
- **Its Modal cost** would be another V2 pool scoring (about $0.06) and a rebuild of `fc4h`
  (CPU, under $0.01).

#### 17.23.5 Steps

1. **Code and rule first.** Write the code in `pipeline/humanise2.py`, reusing humanise1:
   - training of H16–H18;
   - the widened RAID human set;
   - the mean rule, the worst-seed limit and the ship pick, with tests.

   Commit the code, this rule and the seed list before any paid call.
2. **Train** H16, H17 and H18 on Modal in parallel, on `fc4h`.
3. **Tell the lead** when training is done and scoring is about to start.
4. **Score on Modal:**
   - H16–H18 on cal, calp, dev and choose, and on the humanised and fresh parts (`choose_fix`);
   - the widened RAID humans, for A, V2 and H16–H18;
   - H14 and H15 as well, from staging, for the outside-the-rule rows.
5. **Verify every staged weights file before the volume is deleted** (new; see the H15 mismatch
   in 17.22):
   - download each model to SSD staging;
   - score 24 fixed windows (12 humanised and 12 fresh human, from `choose_fix`) on the Mac in
     fp32;
   - compare with the saved Modal scores. Pass: median absolute logit difference ≤ 0.01 and
     maximum ≤ 0.05, measured bf16 rounding having been 0.002–0.004 and 0.010–0.018;
   - write the SHA-256 of each file to the report.

   Only when every model passes is `aidetect-robust` deleted. A failing file is fetched again and
   rechecked. If it still fails, the report says so and the volume stays until the lead decides.
   This check runs on the Mac CPU, costs nothing, and takes about two minutes per model.
6. **Report** in a PR against main, not merged, with what got worse stated as plainly as what
   improved.
7. **Stop.** Stage 2 needs its own approval.

#### 17.23.6 Cost and caps (measured prices)

Prices: L4 container at $0.00029392 a second (GPU plus 4 CPUs and 16 GB). Stage 1's measured
times are used.

| Job | Measured basis | Expected | Ceiling |
|---|---|---|---|
| 3 training runs | 1,350 s billed each in stage 1 → $0.40 each | $1.19 | $1.59 (27 min + 3 min start each) |
| Score H16–H18 on cal, calp, dev, choose | 442 s for two models | $0.20 | $0.35 |
| Score H16–H18 on the humanised and fresh parts | 84 s for four models | $0.02 | $0.08 |
| Widened RAID humans: tokens (CPU) and scoring for 7 models, about 2,900 windows | 71 s for V2 on 11,000 windows | $0.06 | $0.15 |
| Upload H14 and H15 weights, volume upkeep | — | $0.01 | $0.03 |
| Weights check (step 5) | Mac CPU | $0 | $0 |
| **Total** | | **about $1.48** | |

- **Modal cap: $2.00.** The ceilings add up to $2.20, so the cap is kept by a start check: each
  job starts only if the spend so far plus its ceiling stays under $2.00. Scoring is the part that
  stops first, so training is never cut mid-run.
- **Poe: 0 points.** The balance stays 165,622.
- **Optional part B, only if separately approved:** Poe cap 40,000 (expected 34,800) and $0.10 more
  on Modal.

#### 17.23.7 Stage 2 after this round

Stage 2 is unchanged from section 17.20, except that it scores the ship pick of rule part 3 rather
than "seed 14":

| Stage 2 job | Calls | Expected points |
|---|---|---|
| Test set B, by deepseek-v4.1-flash-1017 alone | 2,000 | 74,800 |
| Humanised final set, 300 + 300, held-out prompts, seen and unseen humanisers | 600 | 60,000 |
| **Total** | **2,600** | **134,800** |

- **Caps:** Poe 150,000 points; Modal $1.50 without DIPPER, $4.00 with.
- **Balance:** at the expected cost, stage 2 leaves 30,822 of today's 165,622 points; at the cap,
  15,622.
- **Only one model goes to stage 2.** The other seeds are not scored on final-test texts or
  test set B.

If the mean fails, the worst-seed limit fails, or no seed passes on its own, the round stops,
2026.12.4 stays, and stage 2 does not run.

### 17.24 Three-seed round, fixed before any training or scoring

**Approval.** The user's words, relayed by the lead and checked in the lead's transcript: "Merge
PR #17, approved, $2.00 on Modal". The optional stronger dose was not mentioned, so it is not
approved: **zero Poe points this round.**

**Code.** `pipeline/humanise2.py`, tests in `tests/test_humanise2.py`.

**Runs.** H16, H17 and H18 are trained on `fc4h` with seeds 16, 17 and 18, using `humanise1.RECIPE`
unchanged. That includes the quarter-epoch monitor reads (`select_every` 0.25), so the training
is step for step what produced H14 and H15. Only the last checkpoint is a candidate. The `sel`
copies are neither fetched nor read.

**The rule** is section 17.23.2 as approved, coded in `humanise2`:

- `all_checks` on the mean of the three seeds;
- `worst_checks` on each seed;
- `ship_pick` and `decide` for the shipped model.

The mean's intervals come from a bootstrap that resamples papers (checks 2 and 6), with the
three seeds' flags averaged per text.

#### Correction to section 17.23.3: the widened RAID set

Section 17.23.3 was wrong on three counts. I wrote it before reading how check 4 is computed and
before running the exclusions.

1. **Check 4's human rates read clean texts only.** In `robust.measures`, a RAID human counts
   only if its attack is "none". Stage 1's 224 were all clean, not "roughly 112 clean ones". The
   choose half already holds 1,576 attacked human texts, which check 4 never read.
2. **The cached file adds almost no new sources.** After section 17.23.3's own exclusions, the
   set is 2,214 rows from 225 sources, not 2,904 rows from 264. The exclusions removed:
   - 39 sources whose clean text is on the pretraining-overlap list (`pipeline.exclude`); their
     attacked texts are near copies of it, so the whole source goes;
   - 9 rows that leak into our training or calibration data under either leak index (2026.12.3
     and 2026.12.5).

   Duplicate texts were also merged.
3. **The clean texts are exactly stage 1's 224.** What the set adds is 1,990 attacked copies of
   those same sources. There are no new independent humans.

Attack mix of the 2,214 rows:

| Attack | Rows |
|---|---|
| none (clean) | 224 |
| synonym | 225 |
| paraphrase | 225 |
| whitespace | 224 |
| upper_lower | 224 |
| insert_paragraphs | 224 |
| homoglyph | 224 |
| article_deletion | 224 |
| alternative_spelling | 180 |
| perplexity_misspelling | 136 |
| number | 104 |

The counts and the exclusions are in `datasets/humanise2/raid_wide.json` on the SSD.

So the widening does not do what 17.23.3 said it would. It does not add independent humans.
Instead it changes what check 4 measures: false flags on humans become false flags on human text
plus character, word and paraphrase attacks. The live model's rate on the same set is still the
reference.

**As committed, the rule follows the approved text:** check 4's human rates read all 2,214 rows.
Both versions are computed for every model either way: the 224 clean texts, and the widened
clean-only rate (which is the same 224 texts).

**Open, for the user, before any scoring:**

- **(i) Keep the widened set** as approved, or
- **(ii) Return check 4's human rates to stage 1's 224 clean texts** and report the widened set
  outside the rule.

I recommend **(ii)**:

- the widening was approved for more independent humans, and it gives none;
- homoglyph and whitespace attacks are not how academic text reaches the app.

Training does not depend on this choice, so it starts now. Scoring waits for the answer.

#### Modal jobs and ceilings

The cap is $2.00. Each job starts only if the measured spend so far plus its ceiling stays under
$2.00.

| Job | Settings | Ceiling |
|---|---|---|
| Train H16–H18 in parallel | `RB_TIMEOUT_MIN=27`, `RB_STARTUP_S=180` | $1.59 |
| `prepare-fourclass` tokens | CPU | $0.11 |
| Score H16–H18 on cal, calp, dev and choose | `RB_TIMEOUT_MIN=15` | $0.32 |
| `prepare-fix` on `humanise2/fix.parquet` | CPU | $0.11 |
| Score H16–H18 on h1v2, fv2 and rwv2 | `RB_TIMEOUT_MIN=6` | $0.16 |
| Score A, V2, H14 and H15 on rwv1 and rwv2 | `RB_TIMEOUT_MIN=6`; weights uploaded from SSD staging, no compute | $0.16 |

**Weights check before the volume is deleted** (section 17.23.5, step 5):

- H16–H18 are fetched to `datasets/staging_models/humanise2-<date>/models/`;
- each passes `python -m pipeline.humanise2 verify`: 24 windows on the Mac in fp32 against the
  saved Modal scores, median ≤ 0.01 and maximum ≤ 0.05;
- the SHA-256 of each file is recorded.

`aidetect-robust` is deleted only after all three pass.

#### Decision on the RAID set: choice (ii), made before any scoring

The lead chose **(ii)** as coordinator. It is not the user's words: the lead is telling the user,
who can overrule it before scoring starts. The reasons the lead gave:

- the widening was approved as "more independent humans", and it does not deliver that;
- (i) would silently change what check 4 measures, and no limit was ever set for attacked human
  text;
- (ii) is check 4 exactly as stage 1 used it, chosen before any score of H16–H18 exists.

**What changes in the rule.** Check 4's human rates (≤ 1 % at the 1 % point, ≤ 5 % at the 5 %
point, or live's rate if higher) read **stage 1's 224 clean RAID humans**, as in stage 1. This
applies to the mean rule, the worst-seed limit and the shipped seed. `humanise2.report` asserts
the 224.

**The one-text knife edge remains.** On 224 texts, one text moves a rate by 0.45 points. The
5 % limit is 11.2 texts, so 11 flagged passes and 12 fails, and H14 failed at 12. The report
shows the count out of 224 next to every rate. For the means, that count can be a fraction.

**The widened set is reported outside the rule for every model.** The report shows:

- all 2,214 rows (clean plus attacked), with counts;
- the clean-only rate, which is the same 224 texts as check 4.

There is no change to spend.

### 17.25 Three-seed result: the recipe fails on average, 2026.12.4 stays

The rule is section 17.24 as committed in `9028b98`, before any scoring, with check 4 on the 224
clean RAID humans. Full tables are in `research/data/reports/humanise_seeds.md` and `.json`.

**Verdict.** Every part of the rule fails:

- **The three-seed mean fails three checks:**
  - RAID humans at the 5 % point: 7.1 % (16 of 224), against a limit of 5 %;
  - RAID humans at the 1 % point: 1.2 % (2.7 of 224), against a limit of 1 %;
  - polished AI: 69.0, against a floor of 69.9.
- **The worst-seed limit fails twice:** H17 on RAID humans (2.2 % and 8.0 %), and H18 on polished
  AI (63.4).
- **No seed passes all seven checks alone.** Every new seed fails RAID humans at the 5 % point.

So nothing ships, and stage 2 does not run.

**The main finding.** The RAID human failure is not the one-text knife edge stage 1 suggested.

| | H16 | H17 | H18 | H14 | H15 | Live |
|---|---|---|---|---|---|---|
| RAID humans flagged at the 5 % point (of 224) | 15 | 18 | 15 | 12 | 11 | 8 |

The limit is 11.2. H15's pass was the low end of the spread. The recipe raises false flags on
clean RAID human abstracts at the 5 % point, by about 7 texts in 224 against live. The widened
set, reported outside the rule, agrees: at the 5 % point live flags 4.4 % (97 of 2,214), against
6.7–7.8 % for H16–H18. V2, the four-class model without humanised data, flags 15 of 224 too, so
the rise comes from the four-class recipe, not from the humanised data.

**What improved (mean of H16–H18, live in brackets):**

| Measure | Mean of H16–H18 | Live |
|---|---|---|
| Humanised AI caught | 73.3 | 38.3 |
| Edited AI | 67.8 | 46.4 |
| Polished human false flags | 2.7 | 6.7 |
| Humanised human false flags | 1.3 | 3.9 |
| Back-translated AI | 26.8–45.4 by seed | 11.6 |
| Fresh pool humans at the 5 % point | 0.6–1.1 by seed | 2.0 |
| Unedited AI | 83.1 | 82.3 |
| RAID AI caught | 87.7 | 85.0 |

The humanised AI gain's interval is +26.1 to +43.6 points.

**What got worse:**

| Measure | H16–H18 (mean or range) | Live |
|---|---|---|
| RAID humans at the 5 % point | 7.1 % | 3.6 % |
| RAID humans at the 1 % point | 1.2 % (H17 alone: 2.2 %, 5 of 224) | 0.4 % |
| Polished AI | 69.0 (H18: 63.4) | 72.9 |
| RAID AUROC | 0.9826–0.9837 | 0.9847 |

The AUROC dip is within the allowed 0.005.

**The seed spread is large.** These are the gaps between the highest and lowest of H16–H18, on
the same texts:

| Measure | Spread (points) |
|---|---|
| Edited AI | 13.4 (60.7 to 74.1) |
| Humanised AI | 17.5 |
| Polished AI | 8.9 |
| Unedited AI | 4.7 |

The recipe is unstable across seeds as well as worse on RAID humans. H18 is the weak seed on
almost every AI measure.

**Check 5 without Claude-instant** (reported outside the rule): the mean of H16–H18 is 83.7,
against a floor of 81.0, a pass. H18 fails at 79.4. Without Claude-instant the polished AI check
would pass on the mean, but the RAID human check fails either way, so the verdict does not
change.

**H14, H15 and the five-seed mean** (reported outside the rule): the five-seed mean fails RAID
humans at the 5 % point (6.3 %, 14.2 of 224) and polished AI (68.7).

**Weights check** (section 17.23.5, step 5): H16–H18 were fetched to SSD staging,
`datasets/staging_models/humanise2-20261226/models/`. Each was scored on 24 windows on the Mac in
fp32 against the saved Modal scores:

| Model | Median difference | Maximum difference | SHA-256 (first 12) |
|---|---|---|---|
| H16 | 0.0055 | 0.017 | 33f17dcc1b17 |
| H17 | 0.0035 | 0.012 | fe7490cea114 |
| H18 | 0.0023 | 0.017 | c4e562c4bd61 |

All passed, and the full hashes are in `datasets/humanise2/verify.json`. The Modal volume
`aidetect-robust` was deleted after that: no apps are running, and only `aidetect-bench`
remains.

**Spend:** Modal $1.39 of the $2.00 approved:

| Job | Cost |
|---|---|
| Training | $1.14 |
| Scoring and tokenising | $0.25 |

Poe: 0 points, and the balance stays 165,622. Nothing is in the live folders. Final-test texts
and test set B are untouched.

**What this says about the humanised direction:**

- Humanised and edited AI improve a lot on every seed.
- The four-class recipe raises RAID human false flags at the 5 % point, and it varies by up to 13
  points between seeds.

A further round would have to target RAID-style human abstracts directly, for example as
calibration or training humans. Otherwise it would hit the same wall. That would need a new plan
and approval.

### 17.26 A staging calibration file for testing H16 in the app (not eligible)

**The request.** The user wants to try the result in the app: "After this round I would like to
test what we have, please" (relayed by the lead). The file below changes neither the rule nor
the verdict of section 17.25. Nothing went into the live `calibration/` folder, and nothing was
published.

**Which model: H16, marked not eligible.**

- Nothing passed, so the model is the one the rule's tie-break picks among H16–H18: edited AI
  closest to the three-seed mean (68.5 against 67.8).
- The file says `"eligible": false`, and its `notes` say it fails RAID humans at the 5 % point
  (15 of 224).

**Where the file is.** `datasets/staging_calibration/humanise2-H16-not-eligible/calibration.json`
on the SSD. It is built by `python -m pipeline.humanise2 calibration`.

**What the file holds:**

- **Window:** `window.normaliser_version: 2`.
- **ModernBERT** (`detectors.modernbert`):
  - `model` is `datasets/staging_models/humanise2-20261226/models/H16`, relative to the data
    root, with its `model_sha256` (33f17dcc…);
  - `num_labels: 4`, `ai_classes: [2, 3]`, `features: ["logit"]`;
  - the scaler and coefficients are fitted on H16's accusation logit.
- **Fusion:** ModernBERT only.
- **Thresholds:** exactly the ones the round judged H16 by.
  - They come from `robust.calibrate`, which is 2026.12.4's procedure on the pre-registered
    calibration windows: train-split out-of-fold fusion, and the stricter threshold over the
    academic calibration pools and the unfamiliar pool.
  - Then the round's polished-calibration limit applies. At the 1 % point it does not bind for
    H16: polished calibration humans are flagged at 1.7 %.
  - The code asserts these thresholds equal the report's. Nothing was tuned for the test.
- **Operating points:** measured as `train.py` measures them, on split=test academic English
  windows with no attack, using normaliser version 2. There are 6,278 human and 7,476 AI windows.
  2026.12.4's AI windows were the same 7,476. Its 6,422 human windows included the 144 that the
  pretraining-overlap exclusion has since removed.

  | Target FPR | Threshold | Sensitivity | Specificity | 2026.12.4 |
  |---|---|---|---|---|
  | 1 % | 0.9841 | 0.897 | 0.998 | 0.878 / 0.999 |
  | 5 % | 0.9375 | 0.949 | 0.988 | 0.953 / 0.991 |

**Checked with the backend's own loader.** On PR #18's branch `claude/fourclass-staging`,
`parse_calibration` reads the file. The model path resolves under the data root, the weights'
SHA-256 matches, and the fusion lacks no detector.

**GPT-2 and TF-IDF are left out of the file,** which is the minimum honest version:

- in 2026.12.4 they sit outside the fusion ("calibrated for display only"), and the verdict and
  thresholds use ModernBERT alone;
- fitting them again on version 2 text would cost GPT-2 feature extraction on Modal and would
  change no verdict;
- reusing 2026.12.4's fits would label version 1 fits as if they were made for this file.

What the app does without them, per PR #18's code:

- TF-IDF reports "no calibration provides it" and is unavailable;
- GPT-2 falls back to its uncalibrated default score, which is display only;
- the verdict is unaffected, because `missing_detectors` checks only the fusion's detectors.

If the user wants those panels calibrated, that is a separate small job.

**Cost.** Scoring H16 on the 13,754 test windows took 106 s on L4 ($0.031), plus $0.002 for
tokenising. The round's Modal total is **$1.42 of the $2.00**. The Modal volume was deleted
afterwards, and only `aidetect-bench` remains.
