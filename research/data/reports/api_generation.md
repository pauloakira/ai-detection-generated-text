# Poe generation, 2026-12-04

Provider: Poe (`https://api.poe.com/v1`), OpenAI-compatible chat completions. Model ids as requested; the API returned the same ids.
Points: balance 1,860,145 before the first paid call, 1,652,193 after: **207,952 spent** (cap 300,000), including the pilot and parameter tests.

| Model | Role | Texts | Short (80/150/250 asked) | Long (550 asked) | Median words | Generated (UTC) |
|---|---|---|---|---|---|---|
| `claude-haiku-5.5` | train | 599 | 252 | 347 | 544 | 2026-12-04T04:56 – 2026-12-04T05:30 |
| `gemini-3.8-flash` | train | 600 | 247 | 353 | 488 | 2026-12-04T04:55 – 2026-12-04T06:12 |
| `gpt-5.4-mini` | train | 603 | 222 | 381 | 578 | 2026-12-04T04:55 – 2026-12-04T06:24 |
| `grok-4.3` | held out (unseen_gen) | 405 | 160 | 245 | 358 | 2026-12-04T04:56 – 2026-12-04T06:43 |
| `llama-4-maverick` | train | 600 | 231 | 369 | 496 | 2026-12-04T05:03 – 2026-12-04T05:12 |

Requests: 2815; kept 2807 (finish_reason = stop, >= 40 words). Dropped: 8 pilot answers truncated by hidden reasoning (Haiku 4, Gemini 4; re-requested) and 2 Haiku requests rejected by the provider's safety filter (HTTP 400; those papers have no Haiku text).

Mistral Large 4 and Kimi K2.6 were tried and dropped: hidden reasoning used the whole output budget (2,600–3,000 tokens for an 80-word request) and no text came back. Llama 4 Maverick replaced Mistral. Gemini 3.8 Flash and Claude Haiku 5.5 ran with `reasoning_effort: minimal`.

Prompts: `pipeline.generate.make_prompt` (title + abstract of a peS2o open-access paper); 40 % ask for 80, 150 or 250 words instead of 550. Papers differ per model; each text inherits its paper's group_id and split. Grok-4.3 used only test-split or held-out-field papers.

Local generations kept: Qwen2.5-1.5B-Instruct 1,500 (train); Phi-3.5-mini 80 (small held-out set).

Outputs (SSD, not in git): `<SSD>/datasets/raw/api_<model>.jsonl` (full responses with usage and timestamps) and `localgen_<model>.parquet` (what `pipeline.extract localgen` reads).

# Second batch: informal style, 2026-12-04 (14:03–14:19 UTC)

Approved for style diversity (notes, study notes, summaries, how-tos, emails, diary-style
reflections on everyday topics). Prompts are built in `pipeline/informal.py` from topics and
wordings written there; no user document was used. Generator: `pipeline.generate_api --informal`.

Points: balance 1,652,193 before the first probe call, 1,578,361 after: **73,832 spent**
(cap 90,000), of which 3,816 were model probes and 2,168 the pilot. **Both batches together:
281,784 points** (1,860,145 → 1,578,361).

| Model | Role | Texts | Median words | ≤ 80 | 81–150 | 151–250 | > 250 | plain / bullets / headed |
|---|---|---|---|---|---|---|---|---|
| `claude-sonnet-5.5` (`reasoning_effort: minimal`) | train | 240 | 168 | 55 | 50 | 86 | 49 | 152 / 45 / 43 |
| `gpt-5.4` | train | 270 | 149 | 65 | 74 | 87 | 44 | 157 / 57 / 56 |
| `grok-4.3` | held out (unseen_gen) | 55 | 165 | 14 | 13 | 18 | 10 | 31 / 11 / 13 |

Formats (all models): email 78, how-to 104, note 93, reflection 105, study 89, summary 96.
565 requests, 565 kept, no failures. Gemini 3.1 Pro was probed and dropped (hidden reasoning
filled the 3,000-token budget). Grok-4.3 spent ~1,800 reasoning tokens per informal text, so its
held-out slice is small.

Outputs (SSD): `datasets/raw/api_inf_<model>.jsonl`, `datasets/raw/informal_<model>.parquet`
(not yet read by `pipeline.extract`).

## Human pairing plan (not run: extraction is on hold)

- Informal human text from **MAGE train/valid**, human-labelled rows only (label == 1; never
  `*_human_para`), domains with pre-2023 sources: ELI5, CMV, WritingPrompts, TL;DR (Reddit),
  Yelp reviews, ROCStories. MAGE valid alone has 2,400–3,300 human texts per domain (ELI5 3,146,
  median 158 words; CMV 2,436; Yelp 2,657; TL;DR 2,526; ROCStories 3,284; WritingPrompts 3,133);
  train is ~5.5× larger. Sample about 3 human texts per informal AI text, length-matched to the
  same ≤ 80 / 81–150 / 151–250 / > 250 bands; MAGE train → train, valid → calib, test → test.
- These six domains then leave the unseen-domain test. Unseen domain keeps MAGE IMDb, SQuAD,
  HellaSwag, XSum, DialogSum, CNN, PubMed and the DetectRL-X non-academic domains.
- Formatting confound: 23–25 % of the informal AI texts use markdown (bold, `#` headings,
  `- ` bullets) and the human texts have none. Extraction must strip these markers and
  whitespace normalisation already removes the line structure; check afterwards that the
  TF-IDF model's top features are not bullet or heading artefacts.
- Nothing new needs downloading.
