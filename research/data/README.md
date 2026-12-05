# research/data — corpora, features, training and calibration

Offline pipeline that produces `<SSD>/calibration/<version>/calibration.json` (+ the TF-IDF
joblib) for the detection backend. Method, data choices and the evaluation report:
[`docs/research-data_calibration.md`](../../docs/research-data_calibration.md).

`<SSD>` defaults to `/Volumes/External SSD/_ai_data` (override with `AIDETECT_DATA_ROOT`).
Nothing under `<SSD>` is committed; the repo keeps code, manifests and reports only.

## Setup

```bash
cd research/data
uv venv --python 3.11 .venv && uv sync      # torch, transformers, sklearn, pyarrow, ...
```

Apple Silicon uses MPS fp16 automatically; elsewhere models run on CPU fp32 (slow).

## Re-run from scratch

Each step is resumable and reads only the previous step's compact parquet; raw corpora are
read once (step 2). Times are for an M3 Max with the SSD on USB 2.0.

```bash
python -m pipeline.fetch                         # 1. download corpora + generator models (~16.5 GB, network)
python -m pipeline.extract                       # 2. raw -> <SSD>/datasets/docs/*.parquet (unified schema)
python -m pipeline.generate qwen --n 1500 --batch 16   # 3. long-form AI text, training generator (~1.5 h)
python -m pipeline.generate phi  --n 500  --batch 8    #    held-out generator (stopped at 80)
# 3b. API generations (Poe, paid: needs POE_API_KEY and --pay; see reports/api_generation.md)
python -m pipeline.generate_api --model llama-4-maverick --n 600 --pay   # likewise claude-haiku-5.5,
                                                 #    gemini-3.8-flash, gpt-5.4-mini (600 each)
python -m pipeline.generate_api --model grok-4.3 --n 400 --held-out --pay
python -m pipeline.generate_api --informal --model gpt-5.4 --n 270 --pay --cap 86000   # and
                                                 #    claude-sonnet-5.5 240; grok-4.3 55 --held-out
python -m pipeline.extract mage localgen informal #    add the generations + informal MAGE humans
python -m pipeline.build                         # 4. normalise, dedupe, split by document, window
python -m pipeline.features gpt2                 # 5. GPT-2 LM features per window (~40 min, cached)
python -m pipeline.features modernbert           #    ModernBERT logits per window (cached)
python -m pipeline.train --version 2026.12.0     # 6. detectors, fusion, thresholds -> calibration.json
python -m pipeline.evaluate --version 2026.12.0  # 7. metrics -> reports/eval_<version>.{json,md}
python -m pipeline.validate "/Volumes/External SSD/_ai_data/datasets/staging_calibration/2026.12.0/calibration.json" --rescore 2000
python -m pipeline.publish 2026.12.0             # 8. copy the validated version to <SSD>/calibration/ (what the app loads)
python -m pipeline.manifest                      # provenance.json (checksums, counts, skipped sources)
```

Steps 5–7 never re-run a language model once the feature parquet exists; re-training or
re-calibrating takes a few minutes.

## Layout

| Path | What |
|---|---|
| `pipeline/textnorm.py` | **The shared contract**: normalisation + 400/50-word windows. Pure stdlib. |
| `pipeline/fetch.py` | Source list (URL, licence, role) and downloads; writes `manifests/downloads.json` |
| `pipeline/extract.py` | Per-source filtering/sampling into one document schema |
| `pipeline/generate.py` | Local long-form AI academic text, paired with peS2o papers |
| `pipeline/generate_api.py` | Same prompts through Poe / OpenRouter (resumable, retries, point cap; billed only with `--pay`) |
| `pipeline/informal.py` | Informal-register tasks (everyday topics, formats, lengths) |
| `pipeline/zeroshot.py` | GPT-2 vs Qwen2.5-1.5B / Binoculars zero-shot comparison (diagnostic) |
| `pipeline/diagnose.py` | Score an external document's windows read-only (scratch output only) |
| `pipeline/publish.py` | Copy a validated version to the folder the app loads |
| `pipeline/splits.py` | Document-level split rules (train / calib / test / unseen_domain / unseen_gen / adversarial) |
| `pipeline/build.py` | Dedupe, window, write `<SSD>/datasets/windows/windows.parquet` |
| `pipeline/features.py` | Batched GPT-2 / ModernBERT feature extraction on MPS |
| `pipeline/train.py` | TF-IDF + per-detector logistic maps + fusion + thresholds |
| `pipeline/evaluate.py` | All reported metrics |
| `pipeline/validate.py` | Contract loader/validator (`--rescore N` re-derives scores from JSON + joblib) |
| `pipeline/manifest.py` | `manifests/provenance.json` |
| `manifests/` | Provenance, download records, window counts (committed) |
| `reports/` | Evaluation JSON/Markdown (committed); logs (ignored) |

## SSD layout

```
<SSD>/hf_cache/hub/            Hub downloads (datasets + models)
<SSD>/datasets/docs/           one parquet per source, unified document schema
<SSD>/datasets/raw/            local generations (localgen_*.parquet)
<SSD>/datasets/windows/        windows.parquet (normalised window text + split)
<SSD>/datasets/features/       gpt2/ and modernbert/ part-*.parquet keyed by win_id
<SSD>/calibration/<version>/   calibration.json, classical_tfidf.joblib (published; staging + scores.parquet in datasets/staging_calibration)
```
