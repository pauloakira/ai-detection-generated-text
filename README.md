# AI-Generated Text Detector

A **local-first, offline** desktop app (macOS / Linux) that detects whether text
was likely written by an LLM. Your text never leaves the machine.

- **Architecture & decisions:** [`docs/research-software_engineer.md`](docs/research-software_engineer.md)
- **Backend:** Python + FastAPI inference sidecar (the ML lives here)
- **Shell/UI:** Tauri (Rust) + React + TypeScript
- **Prior research:** [`_legacy/`](_legacy/) (Naive Bayes / CNN / BiLSTM)

## Monorepo layout

```
.
├─ docs/           # architecture & engineering guidelines
├─ backend/        # Python FastAPI inference sidecar (domain / application / infra / api)
├─ src/            # React + TS frontend (domain / application / infrastructure / presentation)
├─ src-tauri/      # Rust desktop shell + Python sidecar supervisor
└─ _legacy/        # original research code, kept for training/reference
```

Both `backend/` and `src/` follow the same **layered / hexagonal** design:
a framework-free Domain, an Application (orchestration) layer, Infrastructure
adapters, and an outer edge (FastAPI routers / React components). Detection
methods are **Strategy** adapters behind one `Detector` port, fused by an
**Ensemble** — add a method by writing one adapter, nothing else moves.

## Run it (development)

### 1. Backend (inference sidecar)

```bash
cd backend
python3.13 -m venv .venv && source .venv/bin/activate   # Python ≥ 3.11
pip install -e ".[dev,transformers]"   # drop ",transformers" for the Lite tier only
MODELS_DIR="/Volumes/External SSD/_ai_data" \
  uvicorn app.main:app --host 127.0.0.1 --port 8756
# → http://127.0.0.1:8756/docs   (OpenAPI)
pytest                            # unit + API tests (no models needed)
```

**Tiers.** The dependency-free `HeuristicDetector` (Lite) always runs. The Standard tier
adds `LMFeaturesDetector` (GPT-2 features + Fast-DetectGPT criterion) and `EncoderDetector`
(ModernBERT); their weights are read offline from the Hugging Face cache under `MODELS_DIR`
(`$MODELS_DIR/hf_cache/hub/models--openai-community--gpt2`, `…--GeorgeDrayson--modernbert-ai-detection`).
`MODELS_DIR` defaults to the OS app-data folder (`~/Library/Application Support/com.pauloakira.aitextdetector/models`
on macOS); quote it when it contains spaces. Models load in a background thread at startup —
the API answers on Lite meanwhile — and `GET /models/status` reports the active tier.
If `MODELS_DIR` or a model is missing, the app stays on Lite and says so.

**Calibration.** `$MODELS_DIR/calibration/<version>/calibration.json` (produced by
`research/data`) turns scores into calibrated probabilities with operating points at 1 % and
5 % FPR. The newest valid file by its `created` field is used. It applies only when every detector
in its fitted fusion can run (TF-IDF needs scikit-learn, part of the `transformers` extra);
otherwise results are labelled **uncalibrated** and must not be read as evidence. A calibration
fitted on locally fine-tuned ModernBERT weights names them with `detectors.modernbert.model`
(a folder relative to `MODELS_DIR`) and `model_sha256` (of its `model.safetensors`); the app loads
that folder only if the hash matches, and otherwise reports ModernBERT unavailable (so results read
uncalibrated) with the reason in `GET /models/status`. Other settings:
`DEVICE` (auto/cpu/mps), `INFERENCE_BATCH` (default 8), `LOAD_MODELS=0`, `CALIBRATION_VERSION`,
`MAX_UPLOAD_MB` (default 50) — see `backend/app/infrastructure/settings.py`.

**Four-class models and normaliser version 2.** A calibration may name a k-class ModernBERT head
with `detectors.modernbert.num_labels` and `ai_classes` (e.g. 4 and `[2, 3]`); the score is then
the logit of P(those classes). Without them the model must be binary and label 1 is AI, as before;
a k-class model never runs under a calibration fitted on a binary one. `window.normaliser_version: 2`
adds glue repair (`repair_glue` in `research/data/pipeline/textnorm.py`) before windowing; absent
means version 1.

**Testing a staging candidate** (nothing is written to `MODELS_DIR`'s `models/` or `calibration/`):

```bash
cd backend
MODELS_DIR="/Volumes/External SSD/_ai_data" \
CALIBRATION_FILE="/Volumes/External SSD/_ai_data/datasets/staging_calibration/<version>/calibration.json" \
ENCODER_MODEL_DIR="/Volumes/External SSD/_ai_data/datasets/staging_models/humanise1-20261226/models/H15" \
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8756
```

`CALIBRATION_FILE` loads exactly that file instead of the newest under `calibration/`.
`ENCODER_MODEL_DIR` loads that ModernBERT folder instead of the one the calibration names; the
calibration's `model_sha256`, if any, must still match its `model.safetensors`. Either may be used
alone; unset, behaviour is unchanged. Without a calibration fitted for the candidate the report
reads **uncalibrated** (plumbing check only).

**Long documents.** `POST /documents/analyze` (multipart: `file`, `mode=full|quick`) accepts
PDF, DOCX, TXT and Markdown and streams per-passage results and a final report as
server-sent events. The UI's *Document* tab drives it.

The `NaiveBayesDetector` abstains until you export a trained vectorizer + model into
`backend/artifacts/` (see `_legacy/`).

### 2. Frontend + desktop shell

```bash
npm install
npm run dev                       # browser dev against VITE_SIDECAR_URL (default :8756)
npm run tauri dev                 # full desktop app (requires the Rust toolchain)
```

In the packaged app the Rust shell picks a free loopback port + a per-launch
token, spawns the bundled sidecar, and hands the URL/token to the UI via the
`sidecar_info` command — the frontend never hard-codes the backend.

## Packaging

The Python backend is frozen with **PyInstaller** into a single executable and
bundled as a Tauri `externalBin` (`src-tauri/binaries/detector-backend`), built
per platform in CI (`aarch64`/`x86_64` macOS, Linux). See docs §10.
