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
