# AI-Generated Text Detection — State of the Art & What We Should Build

A curated review of current research on detecting LLM-generated text, filtered through
**our constraint**: the detector must run **locally and offline** on a consumer laptop
(macOS / Linux; CPU, or Apple-Silicon GPU via MPS), be **explainable**, and slot into the
`Detector` port + `EnsembleDetector` from
[`research-software_engineer.md`](research-software_engineer.md) §5, §8.

Disk / RAM / latency numbers for every candidate model are measured in
[`research-local_footprint.md`](research-local_footprint.md).

> **Verification status (2026-11-28):** every quantitative claim below was checked against
> the primary source (paper full text or the authors' code README). Corrections made during
> that pass are listed in [§7](#7-verification-log). Numbers are quoted with their metric —
> AUROC, F1 and "accuracy at a fixed FPR" are **not** interchangeable.

> **TL;DR.** Build a **local feature ensemble** first: one small causal LM gives us
> perplexity / log-rank / entropy features **and** a Fast-DetectGPT score from the *same*
> forward pass; add stylometry and our classical TF-IDF model; fuse with a small
> meta-classifier trained and **threshold-calibrated on our own data**. Add a fine-tuned
> encoder (a ready-made ModernBERT detector exists) as a second family. Treat 7B-class
> zero-shot methods (Binoculars, full-size Fast-DetectGPT) as an opt-in power mode.
> **Normalize Unicode before scoring** — the most damaging attacks in the largest benchmark
> are homoglyph and zero-width tricks, which normalization defeats almost for free.

---

## 1. The landscape at a glance

| # | Family | Representative work | What runs locally | Headline result (metric) | Generalization |
|---|--------|--------------------|-------------------|--------------------------|----------------|
| A | Token statistics | GLTR, perplexity, log-rank, entropy | 1 small causal LM | weak alone; strong as features | metric-based methods held up well across domains in RAID |
| B | Probability curvature (zero-shot) | DetectGPT → **Fast-DetectGPT** | 1 causal LM (paper: 2.7B–6B) | AUROC **0.9887** white-box / **0.9338** black-box | good; improves with bigger scoring models |
| C | Two-model zero-shot | **Binoculars** | 2 causal LMs (paper: 2 × Falcon-7B) | **>90%** TPR at **0.01% FPR** (ChatGPT) | best open detector in RAID |
| D | Feature search + classifier | **Ghostbuster** | weak LMs + linear classifier | **99.0 F1** across domains | strong, **but reference impl calls OpenAI's API** |
| E | Fine-tuned encoder | RoBERTa / DeBERTa-v3 / ModernBERT | 1 encoder (125–185M params) | ModernBERT AUC **.986** in-dist / **.943** OOD | weakest family in RAID; degrades out-of-domain |
| — | Watermarking | KGW green-list | — | only detects **opted-in** models | not a general detector |

---

## 2. Training-free (zero-shot) methods

Score how "surprising" the text is to a reference language model. No labels, no training —
but the decision **threshold still has to be calibrated** (see §4, finding 1).

### A. Token statistics — GLTR, perplexity, log-rank
**GLTR** (Gehrmann, Strobelt & Rush, ACL 2019 demo) shows per-token rank / probability /
entropy under a reference LM; machine text over-uses high-rank tokens. Features: mean
log-likelihood (perplexity), mean log-rank, entropy, top-k fraction.
- **Cost:** one forward pass of a small LM (GPT-2 family, Qwen2.5-0.5B).
- **Caveat (RAID):** GLTR at a naive threshold has a **100% false-positive rate**; it is only
  usable with calibration, and is best treated as **features** for a classifier.

### B. Probability curvature — DetectGPT → Fast-DetectGPT
**DetectGPT** (Mitchell et al., ICML 2023): model samples sit in negative-curvature regions of
the model's log-probability; it scores the drop under ~100 T5 perturbations. Improved
GPT-NeoX-20B fake-news detection from 0.81 to **0.95 AUROC** — but needs many forward passes.

**Fast-DetectGPT** (Bao et al., ICLR 2024) replaces perturbation with an analytic
**conditional probability curvature**: **340× faster**, **~75% relative** improvement.
- AUROC **0.9887** (white-box, 5 source models) and **0.9338** (black-box, ChatGPT/GPT-4).
- At **1% FPR** it catches **80–87%** of ChatGPT text (the paper reports both figures, in the
  intro and the usability section). **GPT-4 is harder: 89% recall needs FPR ≤ 10%.**
- **Models:** the paper's black-box setup uses **GPT-J-6B** (sampling) / **GPT-Neo-2.7B**
  (scoring); the local demo defaults to GPT-Neo-2.7B for both; experiments ran on an
  A100-80GB. The authors' README (Jan 2026) ranks scoring models
  **Llama3-8B > Falcon-7B ≫ GPT-J-6B / GPT-Neo-2.7B** — stronger detection wants *bigger* models.
- **Why it matters for us:** with the same model for sampling and scoring, the criterion is
  computed from the **logits of one forward pass** — the pass we already run for family-A
  features. A small-model Fast-DetectGPT score is therefore *free*; its accuracy at small
  model sizes is unpublished and must be measured on our data.

### C. Two-model zero-shot — Binoculars
**Binoculars** (Hans et al., ICML 2024) divides the observer's log-perplexity by a
**cross-perplexity** between two closely related models, cancelling prompt-induced perplexity
swings. **>90% of ChatGPT samples detected at 0.01% FPR** with no training data.
- **Models:** perplexity from **Falcon-7B-Instruct**; cross-perplexity from **Falcon-7B** and
  **Falcon-7B-Instruct**. The paper notes it works best when the two models are very close
  in performance (a base/instruct pair).
- **RAID:** best open-source detector overall (**79.6%** accuracy at 5% FPR) and the best at low
  FPR — but loses **−41.9** points to homoglyphs and **−36.1** to synonym swaps.
- **Authors' own caveat:** the implementation is "for academic purposes only and should not be
  considered as a consumer product"; it is stronger on English than other languages.
- **For us:** 2 × 7B is a power-mode option only (sizes in the footprint doc). A small
  same-family pair (e.g. Qwen2.5-1.5B base + instruct) follows the paper's design but is
  **not validated** by the paper.

---

## 3. Training-based methods

### D. Feature search + classifier — Ghostbuster
**Ghostbuster** (Verma et al., NAACL 2024) runs text through weaker language models, searches
over combinations of their token-probability features, and trains a linear classifier.
**99.0 F1** across domains (+5.9 over prior best); gains in cross-domain (+7.5), cross-prompt
(+2.1) and cross-model (+4.4) generalization; also tested on paraphrase attacks and
non-native writers.
- **Correction vs. earlier draft:** the **reference implementation is not offline**. Its
  features come from **unigram / trigram models plus OpenAI `ada` and `davinci` log-probs**,
  and `classify.py` requires an `--openai_key`. Those GPT-3 base models are no longer served.
- **For us:** the *recipe* (weak-LM features → structured feature search → linear classifier)
  is exactly our ensemble design and ports to local LMs — but we must **re-train it**, and
  the **99.0 F1 does not transfer**; we only learn our number by measuring it.

### E. Fine-tuned encoders (RoBERTa / DeBERTa-v3 / ModernBERT)
Fine-tune an encoder on human-vs-AI text. Started with OpenAI's **RoBERTa GPT-2 output
detector**. High in-domain, weaker out-of-domain:
- **ModernBERT** fine-tuned on MAGE: AUC **.986** in-distribution / **.943** OOD (arXiv
  2502.15654), comparable to MAGE's Longformer (.99 / .94). The model is **published**:
  `GeorgeDrayson/modernbert-ai-detection` (Apache-2.0, 571 MB).
- **RAID:** the RoBERTa-based detectors were among the weakest (RoBERTa-L GPT-2 **56.7%** at
  5% FPR) and metric-based detectors beat neural ones on unseen domains/languages (RAID
  Tables 7 & 14).
- A fine-tuned Longformer drops **>20%** OOD (cited in arXiv 2406.15583); a cross-domain study
  cited there found **RoBERTa generalized worst despite the best in-domain score**.
- 2601.07974 (XLM-RoBERTa-base vs DeBERTa-v3-small) finds generalization tracks *linguistic
  feature shift* (tense, pronoun frequency) between train and test — i.e. our training corpus
  must cover the domains our users write in.
- **For us:** a second detector *family* that fails differently from the zero-shot scores —
  valuable in an ensemble, never alone.

### Watermarking (KGW) — context only
**A Watermark for LLMs** (Kirchenbauer et al., ICML 2023) promotes a secret "green list" of
tokens and tests for it. Strong when present, but it **only detects models that chose to
watermark**. Out of scope (a KGW checker could be a bonus signal later).

---

## 4. Reality check — benchmarks, robustness, false positives

**RAID** (Dugan et al., ACL 2024): 6M+ generations, 11 generators, 8 domains, 11 attacks,
4 decoding strategies; **12 detectors** (8 open, 4 closed); metric = **accuracy at FPR = 5%**.

1. **Default thresholds are dangerous.** At naive thresholds, open-source detectors have huge
   FPRs — **Fast-DetectGPT 47.3%** and **GLTR 100%** at τ = 0.5. RAID's advice: calibrate the
   threshold on in-domain human text. → *We ship calibrated thresholds, not 0.5.*
2. **Character-level attacks are the killers.** All detectors except GPTZero were hurt by
   **homoglyphs** (GPTZero −0.3%; five others **−40.6%** on average). Zero-width spaces and
   whitespace insertion also hurt. → *Unicode NFKC normalization + confusable mapping +
   stripping zero-width characters before scoring is cheap and high-value.*
3. **Paraphrase is detector-specific.** In RAID, paraphrasing barely moved Binoculars (+0.7) and
   *raised* the RoBERTa detector (+16.2). But the dedicated paraphrase study **DIPPER** (Krishna
   et al., NeurIPS 2023) drops DetectGPT from **70.3% → 4.6%** at 1% FPR. → *Test our ensemble
   against a paraphraser; don't assume either outcome.*
4. **Metric-based beats neural off-domain** (RAID Tables 7 & 14) — the main argument for keeping
   a zero-shot score in the ensemble.
5. **Repetition penalty / sampling strategy** changes reduce accuracy for most detectors.

Other benchmarks worth using for evaluation splits: **M4GT-Bench** (multilingual, multi-generator,
ACL 2024), **MULTITuDE** (11 languages, EMNLP 2023), **DetectRL** (real-world edits and noise,
NeurIPS 2024 D&B). A stylometric/statistical study found accuracy drops **10–25%** when the
test set mixes domains, and a further **1–15%** on unseen domains (cited in 2406.15583).

**Product consequences** (already reflected in our domain design):
- Report **TPR at a fixed low FPR** (1% / 5%), never raw accuracy.
- Keep the **`uncertain`** band; show the per-signal breakdown so disagreement is visible.
- State limitations in the UI: short texts, non-English, heavily edited or paraphrased text.
- Version every model and threshold; verdicts carry `model_set_version`.

---

## 5. Recommendation — the algorithm we build

All phases are adapters behind the existing `Detector` port. Sizes and timings: see the
footprint doc.

### Phase 1 — local feature ensemble 🟢
- `TextNormalizer` (preprocessing, not a detector): NFKC, confusable/homoglyph folding,
  zero-width & odd-whitespace stripping. Runs before everything else.
- `LMFeaturesDetector` — **one small causal LM, one forward pass** → mean log-likelihood,
  log-rank, entropy, top-k fraction **and the Fast-DetectGPT analytic criterion**.
  Candidates: GPT-2 (124M) or Qwen2.5-0.5B — pick by measured AUROC on our data.
- `StylometricDetector` — burstiness, type-token ratio, punctuation / function-word stats
  (grows out of today's `HeuristicDetector`).
- `ClassicalMLDetector` — TF-IDF + NB / logistic regression migrated from `_legacy/`.
- `MetaClassifier` — logistic regression / gradient boosting over all features
  (Ghostbuster-style), **trained on our corpus**, threshold **calibrated to a target FPR**.

### Phase 2 — fine-tuned encoder 🟡
- `EncoderDetector` — start from the published ModernBERT detector to get a baseline fast;
  then fine-tune ModernBERT-base or DeBERTa-v3-small on a corpus matching our users' domains
  (RAID / M4GT / DetectRL subsets). Ensemble member, never solo.

### Phase 3 — opt-in power mode 🔵
- `FastDetectGPTDetector` (large) — a 7–8B scoring model; the authors report big gains over
  small models.
- `BinocularsDetector` — Falcon-7B pair (paper-validated) or a small same-family pair
  (experimental). Off by default, gated on available RAM/GPU, quantized where possible.

### Evaluation gate (every phase)
- Held-out splits: in-domain, **unseen domain**, **unseen generator**, **adversarial**
  (homoglyph, synonym, paraphrase).
- Metrics: AUROC, **TPR@1%FPR**, **TPR@5%FPR**, calibration error; tracked per model version.

### Long documents — full scan and sampled estimate

*Added 2026-11-30. This subsection is standard statistics, not part of the
2026-11-28 verification pass. The timings are computed from the footprint doc's
per-window latencies; none of them were measured on a real thesis.*

A thesis runs 300–600k characters. That is about 340 windows of ~400 words for an
80k-word thesis. RAG does not fit: retrieval would deliberately skip passages, and
detection has to cover all of them. Two application-layer strategies sit behind the
same `/analyze` contract; neither changes any detector code.

```mermaid
flowchart TD
    A[Upload: PDF / DOCX / TXT / MD] --> B[Extract & normalize<br/>strip references, quotes, equations, tables, front matter;<br/>Unicode / homoglyph folding]
    B --> C[Split into windows<br/>~400 words, slight overlap, chapter-aware]
    C --> D[Cheap detector on every window<br/>heuristic + TF-IDF, ms each]
    D --> E[FullScanStrategy · default]
    D --> F[SampledEstimateStrategy · Quick estimate]
    E --> E1[Cascade: expensive detector where<br/>the cheap one is unsure]
    E1 --> E2[Highlight map: every passage scored]
    F --> F1[Stratified sample<br/>chapter × cheap-score band, Neyman allocation]
    F1 --> F2[Expensive detector on the batch]
    F2 --> F3[Estimate: prediction-powered inference<br/>+ Rogan–Gladen error correction]
    F3 --> F4{Interval narrow enough?<br/>or SPRT decided?}
    F4 -- no: next batch --> F1
    F4 -- yes --> G
    E2 --> G[Report: % likely AI ± margin,<br/>per chapter, flagged passages, uncertain band]
```

**`FullScanStrategy` (default).** Score every window and stream each result to the UI
as it finishes (server-sent events), so the highlight map fills in live. The cascade
runs the expensive detector only where the cheap one is not confident. That might cut
runtime 2–5×; this is an estimate, not a measurement. Memory stays flat, because each
window is scored on its own (≤ 512 tokens). Standard tier: ~60 s CPU, ~15–20 s MPS for
340 windows.

**`SampledEstimateStrategy` ("Quick estimate").** Estimate the AI fraction from a sample,
with a confidence interval. This is worth most for the Power tier, where a 7B model makes
a full scan take tens of minutes.

| Question | Sampling answers it? |
|---|---|
| What % of the document looks AI-written? | Yes, as an estimate ± margin |
| Is the whole document AI-written? | Yes, quickly: a sequential test stops after a few dozen windows |
| Is *any* of it AI-written? | Weakly. Zero flags in *n* samples bounds the AI share at ≤ 3/*n* (95%, "rule of three") |
| Which passages? | Only the sampled ones |

Worst-case (p = 0.5) margin of error at 95%, N = 340 windows, with finite-population
correction:

| Windows sampled | Share | Margin | GPT-2 tier, CPU / MPS |
|---|---|---|---|
| 60 | 18% | ±11.5% | ~11 s / ~3 s |
| 100 | 29% | ±8% | ~18 s / ~5 s |
| 150 | 44% | ±6% | ~26 s / ~8 s |
| 340 (full scan) | 100% | none (sampling error) | ~60 s / ~15–20 s |

What makes it "smart":
1. **Stratify by chapter.** AI-written text comes in contiguous blocks, so spreading the
   sample stops a whole chapter from being missed. It also gives per-chapter estimates.
2. **Two-phase sampling with prediction-powered inference (PPI).** The cheap detector has
   scored every window, and its score bands serve as strata. The expensive budget goes
   where the cheap detector is unsure (Neyman allocation). The windows scored by both
   detectors then correct the cheap detector's bias across the whole document. PPI keeps
   the confidence intervals valid, and they are usually much tighter than sampling alone.
3. **Sequential stopping.** Sample in batches until the interval is narrow enough, or until
   Wald's SPRT decides "all AI" or "all human".
4. **Adaptive neighbour sampling.** When a sample is flagged, score its neighbours to find
   where the AI block starts and ends. This recovers part of the highlight map cheaply.
5. **Correct for detector error.** A detector's raw flag rate is biased. The Rogan–Gladen
   estimator corrects it, and its inputs come from the calibration step:
   `true = (observed + specificity − 1) / (sensitivity + specificity − 1)`.
   Example: specificity 99% and sensitivity 80% turn an observed 20% into ≈ 24%.

**Report wording.** Present the result as evidence for review: "24% ± 8% likely AI", per
chapter, with the uncertain band shown. Never present it as a verdict on the author.

---

## 6. Reading list

**Surveys**
- Wu et al. — *A Survey on LLM-Generated Text Detection: Necessity, Methods, and Future Directions*, Computational Linguistics 51(1), 2025 — [MIT Press](https://direct.mit.edu/coli/article/51/1/275/127462/A-Survey-on-LLM-Generated-Text-Detection-Necessity)
- *Detecting AI-Generated Text: Factors Influencing Detectability with Current Methods* — [arXiv:2406.15583](https://arxiv.org/abs/2406.15583)

**Zero-shot**
- Gehrmann, Strobelt & Rush — *GLTR*, ACL 2019 (demo)
- Mitchell et al. — *DetectGPT*, ICML 2023 — [arXiv:2301.11305](https://arxiv.org/abs/2301.11305)
- Bao et al. — *Fast-DetectGPT*, ICLR 2024 — [arXiv:2310.05130](https://arxiv.org/abs/2310.05130) · [code](https://github.com/baoguangsheng/fast-detect-gpt)
- Hans et al. — *Spotting LLMs With Binoculars*, ICML 2024 — [arXiv:2401.12070](https://arxiv.org/abs/2401.12070) · [code](https://github.com/ahans30/Binoculars)

**Training-based**
- Verma et al. — *Ghostbuster*, NAACL 2024 — [arXiv:2305.15047](https://arxiv.org/abs/2305.15047) · [code](https://github.com/vivek3141/ghostbuster)
- Drayson et al. — *Machine-generated text detection prevents language model collapse* (ModernBERT detector) — [arXiv:2502.15654](https://arxiv.org/abs/2502.15654) · [model](https://huggingface.co/GeorgeDrayson/modernbert-ai-detection)
- *Explaining Generalization of AI-Generated Text Detectors Through Linguistic Analysis* — [arXiv:2601.07974](https://arxiv.org/abs/2601.07974)

**Benchmarks & robustness**
- Dugan et al. — *RAID*, ACL 2024 — [arXiv:2405.07940](https://arxiv.org/abs/2405.07940)
- Krishna et al. — *Paraphrasing evades detectors of AI-generated text* (DIPPER), NeurIPS 2023 — [arXiv:2303.13408](https://arxiv.org/abs/2303.13408)
- Wang et al. — *M4GT-Bench*, ACL 2024 — [arXiv:2402.11175](https://arxiv.org/abs/2402.11175)
- Macko et al. — *MULTITuDE*, EMNLP 2023 — [arXiv:2310.13606](https://arxiv.org/abs/2310.13606)
- Wu et al. — *DetectRL*, NeurIPS 2024 D&B — [arXiv:2410.23746](https://arxiv.org/abs/2410.23746)

**Sampling & estimation (long documents)**
- Angelopoulos, Bates, Fannjiang, Jordan & Zrnic — *Prediction-powered inference*, Science 382, 2023 — [arXiv:2301.09633](https://arxiv.org/abs/2301.09633)
- Rogan & Gladen — *Estimating prevalence from the results of a screening test*, American Journal of Epidemiology 107(1), 1978
- Wald — *Sequential tests of statistical hypotheses*, Annals of Mathematical Statistics 16(2), 1945 (SPRT)
- Cochran — *Sampling Techniques*, 3rd ed., Wiley, 1977 (stratified sampling, Neyman allocation, finite-population correction)

**Watermarking**
- Kirchenbauer et al. — *A Watermark for Large Language Models*, ICML 2023 — [arXiv:2301.10226](https://arxiv.org/abs/2301.10226)

---

## 7. Verification log

Corrections to the first draft of this document, found by checking primary sources:

| Claim in first draft | What the source says | Source |
|---|---|---|
| Ghostbuster is light and offline | Reference implementation needs an OpenAI API key (`ada` / `davinci` log-probs) | Ghostbuster README |
| RAID: "five of eight detectors lost ~40% to homoglyphs" | 12 detectors evaluated; all but GPTZero were hurt; five averaged −40.6% | RAID §6 |
| Paraphrasing "defeats nearly everything" | Not in RAID (Binoculars +0.7, RoBERTa +16.2); shown by DIPPER (DetectGPT 70.3% → 4.6%) | RAID Table 6; arXiv 2303.13408 |
| "DeBERTa generalizes best OOD" | Not supported by the cited paper; claim removed | arXiv 2601.07974 |
| ModernBERT AUC .986 / .943 from *Scientific Reports* | Correct numbers, wrong source: arXiv 2502.15654 (MAGE) | arXiv 2502.15654 |
| Supervised encoders drop 10–25% OOD | That range is for stylistic/statistical methods on mixed domains; fine-tuned Longformer drops >20% OOD | arXiv 2406.15583 |
| Fast-DetectGPT uses GPT-Neo-2.7B / GPT-J-6B | True for the paper; authors now recommend Llama3-8B > Falcon-7B | Fast-DetectGPT README |
| Binoculars: >90% at 0.01% FPR | Confirmed; authors add "academic purposes only, not a consumer product" | Binoculars abstract & README |
| (missing) | Open-source detectors at naive thresholds: FPR up to 47% (Fast-DetectGPT) and 100% (GLTR) | RAID Table 4 |

*Companion docs: [`research-software_engineer.md`](research-software_engineer.md) (architecture),
[`research-local_footprint.md`](research-local_footprint.md) (disk / RAM / latency).*
