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
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # add ".[ml]" for the classical-ML detectors
uvicorn app.main:app --host 127.0.0.1 --port 8756
# → http://127.0.0.1:8756/docs   (OpenAPI)
pytest                            # domain + service unit tests
```

The baseline `HeuristicDetector` runs with no model artifacts. The
`NaiveBayesDetector` abstains until you export a trained vectorizer + model into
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
