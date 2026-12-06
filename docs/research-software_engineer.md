# Software Engineering & Architecture — AI-Generated Text Detector

This document defines the **software-engineering patterns, architecture, and conventions** for
turning the current research code (Naive Bayes / CNN / BiLSTM in `ml.py`, `utils.py`) into a
local, cross-platform **desktop application** that detects LLM-generated text on macOS and Linux.

It answers the open question — **which backend** — and sets the structural decisions the codebase
should follow. It is a living document: keep the [Decision log](#16-decision-log) current as the
project evolves.

> Companion reference: the sibling project [`pretty-markdown/docs/ARCHITECTURE.md`](../../pretty-markdown/docs/ARCHITECTURE.md)
> established the layered/hexagonal + ports-&-adapters style and the ADR-style decision log we
> reuse here. Where the two projects diverge is the backend: `pretty-markdown` is pure
> TS + Rust; this app has a **Python ML core** that shapes everything.

---

## 1. Purpose & non-functional requirements

We are building a **local-first** tool. A user pastes or opens text, and the app returns a
verdict — *human-written* vs *AI-generated* — with a confidence score and per-signal breakdown.
These non-functional requirements (NFRs) drive every architectural choice below:

| NFR | Requirement | Architectural consequence |
|-----|-------------|---------------------------|
| **Local / offline** | Runs entirely on the user's machine; no text leaves the device | Bundle models + inference locally; no cloud API on the hot path |
| **Privacy** | Analyzed text is sensitive (essays, papers, chats) | No telemetry of content; process in-memory; explicit opt-in for anything network |
| **Cross-platform (Unix)** | macOS (Apple Silicon + Intel) and Linux | Tauri (native webview, small binary) over Electron; avoid OS-specific deps |
| **Small footprint** | Desktop download, not a data-center image | Tauri webview (no bundled Chromium); lazy-load heavy models |
| **Responsive UI** | Inference must not freeze the window | Backend runs as a **separate process**; UI talks to it async |
| **Swappable detectors** | Detection science moves fast (see §8) | Detectors behind a stable interface; add/replace without touching the UI |
| **Reproducible** | Same input → same verdict; pinned model versions | Version the model + preprocessing; record it in the result payload |

Reference framing follows Sommerville, *Software Engineering* — architectural design (Ch. 6:
layered, client-server, repository patterns) and dependability/security (Ch. 10-13). The
patterns below are the concrete instantiation of those chapters for this app.

---

## 2. High-level architecture — Tauri shell + Python inference sidecar

The app is a **local client-server system packaged as one desktop binary**. A Tauri (Rust +
webview) shell hosts the UI and supervises a **Python inference process** ("sidecar") that owns
the ML stack. They communicate over **loopback HTTP** (`127.0.0.1`, random free port).

```
┌───────────────────────────────────────────────────────────────┐
│  Desktop app (one bundle, one window)                          │
│                                                                │
│   ┌────────────────────────┐        ┌───────────────────────┐  │
│   │  Frontend (webview)     │  HTTP  │  Python sidecar        │  │
│   │  React + TS             │ ─────► │  FastAPI + Uvicorn     │  │
│   │  presentation + app     │ ◄───── │  ML detection core     │  │
│   └───────────┬────────────┘  JSON   └───────────────────────┘  │
│               │ Tauri IPC (invoke)            ▲                 │
│               ▼                               │ spawns/monitors │
│   ┌────────────────────────┐                  │                 │
│   │  Rust core (src-tauri)  │ ─────────────────┘                 │
│   │  window, fs, sidecar    │  supervises lifecycle             │
│   │  supervisor, secrets    │                                    │
│   └────────────────────────┘                                    │
└───────────────────────────────────────────────────────────────┘
```

**Why a separate process, not a Rust-native or WASM model?**
- The entire existing science is **Python** (scikit-learn, Keras/TensorFlow, gensim, NLTK) and
  the future direction is Python-first (Hugging Face transformers, PyTorch — see §8).
  Re-implementing that in Rust/JS is throwing away the research.
- **Fault isolation**: a model crash or OOM kills the sidecar, not the window. Rust supervises
  and can restart it (Sommerville's fault-tolerance / process isolation).
- **Independent evolution**: the ML team ships model changes without touching UI code, and vice
  versa. The HTTP contract (§9) is the only coupling point.

**Trade-off accepted:** two runtimes to bundle and a local HTTP hop per request. Mitigated by
loopback-only binding, a bearer token the Rust core injects (§14), and keeping the model warm in
the sidecar so requests are inference-only.

---

## 3. Backend decision — Python + FastAPI (not NestJS)

This was the explicit open question. **Decision: Python + FastAPI**, run as a Tauri sidecar.

### The deciding factor: the model lives in Python

Detection is not a CRUD backend — it *is* the ML runtime. scikit-learn, TensorFlow/Keras,
gensim, NLTK, and the transformer/perplexity methods we want next (§8) are **Python-native**.
FastAPI puts the API and the model in **one runtime, one memory space** — a request is a direct
function call into loaded models, no serialization across a language boundary.

Choosing **NestJS would force a Python subprocess anyway** (Node can't run Keras/PyTorch), so we
would end up with *NestJS → Python worker* — the sidecar we already have, plus an extra Node hop
and a second language to maintain. That is strictly more moving parts for zero benefit here.

### Side-by-side

| Dimension | **FastAPI (Python)** ✅ | NestJS (Node/TS) |
|-----------|------------------------|------------------|
| ML ecosystem | Native — sklearn, TF/Keras, PyTorch, HF, gensim in-process | None; must shell out to Python |
| Reuse of current code | Direct — `ml.py`/`utils.py` become the service core | Rewrite or wrap via subprocess |
| Runtime for inference | Single process, model in memory | Node + separate Python worker |
| Async I/O perf | Starlette/Uvicorn (ASGI), comparable to Node for I/O | Excellent, but I/O isn't our bottleneck (CPU/model is) |
| Typed contract / OpenAPI | Pydantic models → auto OpenAPI schema | class-validator DTOs → OpenAPI |
| Structure / DI | Provided by our layering (§5), not the framework | Built-in DI + modules |
| Onboarding | Hours; team already writes Python | Days/weeks if unfamiliar with decorators/DI |
| Packaging as sidecar | PyInstaller → single executable (§11) | pkg/nexe + still-needs-Python |

NestJS's real strengths — opinionated modular structure, a formal DI container — are things we
get from our **own layering and composition root** (§5), and they matter most for large
multi-domain enterprise backends. This is a single-purpose, compute-bound, offline inference
service. **FastAPI is the lower-friction, lower-risk fit.**

> If this ever grows a large, network-facing, multi-domain server (accounts, billing, orgs),
> revisit NestJS **for that tier only** — not for the inference core.

---

## 4. Architectural style — layered / hexagonal on both sides

Both the frontend and the Python backend follow **Clean/Hexagonal architecture**: a
framework-free core surrounded by adapters, with **dependencies pointing inward only**.

### 4.1 Python backend layers

```
   API (FastAPI)  ──►  Application  ──►  Domain  ◄──  Infrastructure
   routers/schemas    detection use-     detectors      model loaders,
   (HTTP adapter)     case orchestration interface +    tokenizers,
                                         Verdict/Signal  weights, NLTK
                                         value objects   (adapters)
```

| Layer | Contains | May import | Must NOT import |
|-------|----------|-----------|-----------------|
| **Domain** | `Detector` interface (port), `AnalyzeRequest`, `Verdict`, `Signal`, `ModelInfo` value objects; scoring/ensembling rules | stdlib only (pure Python) | FastAPI, TF, sklearn, torch |
| **Application** | `DetectionService` orchestrating preprocessing → detectors → ensemble; caching | Domain | FastAPI, concrete detectors |
| **Infrastructure** | Concrete detectors (`NaiveBayesDetector`, `PerplexityDetector`, `TransformerDetector`), model/artifact loaders, `nltk`/`gensim` wrappers | Domain | API |
| **API** | FastAPI routers, Pydantic request/response schemas, DI wiring, error mapping | Application, Domain | — (it's the outer edge) |

The **Domain has zero ML-framework imports** — the same discipline `pretty-markdown` applies to
its React/Tauri boundary. That keeps detection *logic* (thresholds, ensembling, calibration)
unit-testable without loading TensorFlow.

### 4.2 Frontend layers

Identical shape to [`pretty-markdown/docs/ARCHITECTURE.md` §1](../../pretty-markdown/docs/ARCHITECTURE.md):
Domain (entities `Analysis`, `Verdict`) → Application (`AnalysisService`, orchestration) →
Infrastructure (`HttpDetectorClient` calling the sidecar, `TauriFileSystem`) → Presentation
(React). The `DetectorClient` **port** is declared in the frontend Domain; its HTTP implementation
is an Infrastructure adapter, injected at a composition root. The UI never hard-codes the sidecar.

### Dependency inversion in practice (the key seam)

```python
# domain/ports.py            — the interface ("port"); no framework imports
class Detector(Protocol):
    def analyze(self, text: str) -> Signal: ...
    def info(self) -> ModelInfo: ...

# infrastructure/detectors/perplexity.py  — an adapter
class PerplexityDetector:                  # implements Detector structurally
    def analyze(self, text: str) -> Signal: ...

# api/deps.py                — composition root wires adapters → service once, at startup
def build_service() -> DetectionService:
    return DetectionService(detectors=[NaiveBayesDetector(...), PerplexityDetector(...)])
```

Adding a new detection method = write one adapter + register it. No router, service, or UI change.

---

## 5. Design patterns we use

| Pattern | Where | Why |
|---------|-------|-----|
| **Ports & Adapters (Hexagonal)** | `Detector` port + concrete detectors; frontend `DetectorClient` port + HTTP adapter | Decouple detection logic from ML frameworks and the UI from transport |
| **Strategy** | Each `Detector` is an interchangeable strategy (statistical, classical-ML, transformer, perplexity) | Swap/add detection methods at runtime; A/B a new model |
| **Composite / Ensemble** | `EnsembleDetector` runs N detectors and fuses their `Signal`s into one `Verdict` | Combine weak signals into a robust, calibrated score |
| **Chain of Responsibility** | Preprocessing pipeline (clean → tokenize → featurize) as ordered stages | Reuse `utils.py` steps; insert/reorder without rewrites |
| **Facade** | `DetectionService` is the one entry point the API calls | Hide detector wiring/ensembling behind a small surface |
| **Adapter** | `HttpDetectorClient` (frontend) ↔ FastAPI router (backend) | Frontend Domain stays transport-agnostic |
| **Supervisor / Process manager** | Rust core spawns, health-checks, and restarts the Python sidecar | Fault tolerance; app survives a model crash |
| **Repository** | `ModelRepository` loads/caches weights & artifacts from the bundle's resource dir | One place for model lifecycle; warm-load once |
| **Value Object** | `Verdict`, `Signal`, `ModelInfo` (immutable) | Explicit, serializable results; safe to cache and log (no raw text) |
| **DTO + Schema validation** | Pydantic request/response models at the API edge | Validated, typed, auto-documented contract (§9) |

Apply a pattern **only where it removes real duplication or coupling** — the same rule
`pretty-markdown` states. The `Detector` port and the ensemble earn their keep immediately
(they're the extensibility axis); don't add speculative indirection elsewhere.

---

## 6. Folder structure (monorepo)

```
ai-detection-generated-text/
├─ docs/
│  └─ research-software_engineer.md      # this file
│
├─ backend/                              # Python inference sidecar (FastAPI)
│  ├─ app/
│  │  ├─ domain/                         # pure Python — no framework imports
│  │  │  ├─ ports.py                     # Detector protocol
│  │  │  └─ models.py                    # Verdict, Signal, ModelInfo (value objects)
│  │  ├─ application/
│  │  │  └─ detection_service.py         # orchestration + ensemble facade
│  │  ├─ infrastructure/
│  │  │  ├─ preprocessing/               # cleanText, tokenize (migrated from utils.py)
│  │  │  ├─ detectors/                   # naive_bayes.py, cnn.py, lstm.py, perplexity.py, transformer.py
│  │  │  └─ models_repo.py               # load/cache weights from resource dir
│  │  ├─ api/
│  │  │  ├─ routers/                     # /health, /analyze, /models
│  │  │  ├─ schemas.py                   # Pydantic DTOs
│  │  │  └─ deps.py                      # composition root (build_service)
│  │  └─ main.py                         # ASGI app; bind 127.0.0.1:<port> from argv/env
│  ├─ artifacts/                         # versioned model weights, vectorizers, embeddings
│  ├─ tests/
│  └─ pyproject.toml                     # uv/poetry; pinned deps
│
├─ src/                                  # frontend (React + TS) — mirrors pretty-markdown §3
│  ├─ domain/                            # Analysis, Verdict; DetectorClient port
│  ├─ application/                       # AnalysisService, commands
│  ├─ infrastructure/                    # HttpDetectorClient, TauriFileSystem
│  ├─ presentation/                      # components, hooks, theme
│  └─ composition/                       # wire adapters → services
│
├─ src-tauri/                            # Rust shell
│  ├─ src/
│  │  ├─ sidecar.rs                      # spawn/health-check/restart Python; token + port
│  │  └─ main.rs
│  └─ tauri.conf.json                    # bundles the PyInstaller binary as an externalBin
│
├─ research/                             # the current notebook + experiments (ml.py, utils.py, *.ipynb)
└─ README.md
```

The existing `ml.py` / `utils.py` are **not deleted** — they migrate: preprocessing → 
`backend/app/infrastructure/preprocessing/`, each classifier → a `Detector` adapter under
`detectors/`. Keep the notebook and training scripts in `research/` (training is offline; the app
only does inference).

**Training vs. inference are separate concerns.** The app ships *trained artifacts* and runs
inference. Model training/evaluation (cross-validation, the notebook) stays in `research/` and
writes versioned files into `backend/artifacts/`. Never train inside the request path.

---

## 7. Communication contract (frontend ↔ sidecar)

HTTP + JSON over loopback. The contract is the **only** coupling between the two runtimes, so it
is versioned and schema-validated (Pydantic on the server, TS types on the client).

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Readiness probe (Rust supervisor polls this before showing the UI) |
| `/models` | GET | List available detectors + versions (`ModelInfo[]`) |
| `/analyze` | POST | `{ text, options } → Verdict` |

```jsonc
// POST /analyze  →  200
{
  "verdict": "ai_generated",          // "human" | "ai_generated" | "uncertain"
  "score": 0.87,                      // 0..1 probability of AI-generated
  "confidence": "high",
  "signals": [                        // per-detector breakdown (explainability)
    { "detector": "naive_bayes_tfidf", "version": "1.2.0", "score": 0.81 },
    { "detector": "perplexity",        "version": "0.3.0", "score": 0.90 }
  ],
  "model_set_version": "2026.07.0",
  "elapsed_ms": 142
}
```

Rules:
- **Never** put analyzed text in a URL/query string — always the POST body (privacy, §15).
- The response carries **versions** so a verdict is reproducible and auditable.
- Errors are typed JSON (`{ "error": { "code", "message" } }`), mapped from domain failures — not
  raw stack traces.

---

## 8. The detection pipeline & extensibility (the science axis)

Detection accuracy is where this project lives or dies, and the field moves monthly. The
architecture's job is to make **swapping and combining detectors cheap**. Each method is a
`Detector` strategy; the `EnsembleDetector` fuses them.

Roadmap of detector adapters, cheapest → strongest (all behind the same port):

1. **Statistical / classical ML (already built)** — TF-IDF + Naive Bayes, CNN, BiLSTM from
   `ml.py`. Fast, tiny, fully offline. Good baseline and ensemble members.
2. **Zero-shot perplexity methods** — Fast-DetectGPT-style curvature and **Binoculars**
   (perplexity ÷ cross-perplexity from an observer/performer LLM pair). Training-free; strong
   on unseen models but needs a small local LM in the bundle.
3. **Fine-tuned transformer** — a RoBERTa/BERT classifier fine-tuned on human-vs-AI corpora.
   Reported 95–99% in-domain accuracy; heaviest artifact.

**Known limitations to design around** (from current literature, §17): deep detectors
generalize poorly across unseen LLMs/domains and are brittle to **paraphrasing attacks**. Two
architectural responses:
- The **ensemble** hedges — no single detector is trusted alone; the `Verdict` exposes the
  spread so the UI can say *"uncertain"* honestly instead of a false-confident label.
- **Calibration + an `uncertain` band** are first-class in the Domain scoring rules, not an
  afterthought. Over-claiming certainty on a plagiarism-adjacent tool is a real-world harm.

---

## 9. Coding conventions

**Python (backend)**
- Python 3.11+; **type hints everywhere**, checked with `mypy` (or `pyright`) in CI.
- Formatting/lint: **ruff** (lint + format) — one tool, fast. No unformatted code merges.
- One primary export per module; `snake_case` funcs/vars, `PascalCase` classes, `SCREAMING_SNAKE` consts.
- **Domain is pure**: no `import tensorflow`, `sklearn`, `torch`, or `fastapi` under `domain/`.
- Model expected failures as **return values / typed errors**, not bare exceptions on the hot path.
- Immutable value objects (`@dataclass(frozen=True)` / Pydantic `frozen`) for `Verdict`/`Signal`.
- Pin dependencies (lockfile). Inference must be deterministic given fixed artifacts + seed.

**TypeScript (frontend)** — inherit `pretty-markdown` §4: `strict` mode, no `any` (use `unknown` +
narrowing), named exports, immutable domain entities, `Result<T,E>`/discriminated unions for
expected failures, comments explain *why*.

**Rust (shell)** — `cargo fmt` + `clippy`; keep `src-tauri` thin: window, filesystem dialog,
sidecar supervision, secret/token injection. No business logic in Rust.

---

## 10. Packaging & distribution

- **Backend → single executable** via **PyInstaller** (bundles Python + all ML deps + artifacts).
  No Python install required on the user's machine.
- Declared in `tauri.conf.json` as an **`externalBin`** (sidecar). Tauri ships it inside the app
  bundle and the Rust core spawns it at launch.
- **Per-platform builds**: `-aarch64-apple-darwin`, `-x86_64-apple-darwin`, and a Linux target
  (build in CI on each OS; TensorFlow/torch wheels are platform-specific).
- Model artifacts live in the bundle's **resource dir**, loaded once and kept warm.
- Keep the download lean: prefer the smallest models that hit the accuracy bar; lazy-load the
  heavy transformer detector only when selected.

---

## 11. Testing strategy

| Level | Target | Tooling |
|-------|--------|---------|
| **Unit** | Domain scoring/ensembling with **fake detectors**; preprocessing functions | pytest |
| **Contract** | `/analyze` request/response against the Pydantic + TS schema | pytest + schemathesis |
| **ML evaluation** | Accuracy / precision / recall / **cross-validation** per detector on held-out sets | pytest + the existing CV code |
| **Frontend unit/component** | Services with a fake `DetectorClient`; React components | Vitest + Testing Library |
| **Integration** | Frontend ↔ real sidecar over loopback | Vitest / pytest harness |
| **E2E** (later) | Full app flows in the built Tauri bundle | Playwright / Tauri driver |

Principles (shared with `pretty-markdown`): test behavior through public interfaces; **fakes for
ports** (an in-memory detector, a stub client) over mocks; every bug fix gets a regression test;
fast/deterministic — **don't load TensorFlow in Domain unit tests**. ML quality gets its own
gate: track accuracy metrics per model version so a swap can't silently regress detection.

---

## 12. Quality gates & workflow

- **Lint/format:** ruff (Py), Prettier + ESLint (TS), `cargo fmt` + clippy (Rust) — all clean.
- **Type check:** mypy/pyright and `tsc --noEmit` must pass; CI blocks on errors.
- **Tests:** unit + contract green; ML metrics not below the recorded baseline for a model version.
- **Commits:** Conventional Commits (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`).
- **Branches:** feature branch → PR → review → merge to `main`; keep `main` releasable.
- **Checkpoints:** multi-file work commits at logical milestones, not all at the end.
- **Definition of done:** types pass, lint clean, tests green, contract unchanged or versioned,
  docs + decision log updated when behavior changes.

---

## 13. Performance & reliability

- **Warm models:** load weights once at sidecar startup; a request is inference-only.
- **Don't block the UI:** all analysis is async from the frontend; show progress, allow cancel.
- **Supervise the sidecar:** Rust health-checks `/health`; on crash, restart and surface a
  non-fatal banner. One model OOM must not kill the window (process isolation).
- **Bound inputs:** cap analyzed length / chunk long documents; stream partial results if needed.
- **Cache** verdicts by `hash(text + model_set_version)` — re-analyzing identical input is free
  and the key never stores the text itself.
- **Measure before optimizing.** The bottleneck is model inference (CPU/GPU), not the HTTP hop.

---

## 14. Security & privacy

Analyzed text is sensitive; this is a privacy tool, so privacy is a feature, not a footnote.

- **Loopback only:** sidecar binds `127.0.0.1` on a random free port — never `0.0.0.0`.
- **Local auth:** Rust core generates a per-launch **bearer token**, passes it to the sidecar,
  and attaches it to every request — so another local process can't hit the port.
- **No content telemetry:** never log or transmit analyzed text. Logs carry hashes/metrics only.
- **In-memory processing:** don't persist input unless the user explicitly saves a report.
- **No content in URLs/query strings** (§7). No network calls on the analysis path.
- **Supply chain:** pin and lock all deps; models come only from the versioned `artifacts/` dir.

---

## 15. Migration plan (from research code to app)

1. **Extract** — move `utils.py` preprocessing into `backend/.../preprocessing/`; wrap each
   classifier in `ml.py` as a `Detector` adapter. Keep the notebook/training in `research/`.
2. **Serialize artifacts** — export trained vectorizer/weights/embeddings into
   `backend/artifacts/` with a version tag; loaders read from there.
3. **Stand up the API** — `DetectionService` + `/analyze`, `/models`, `/health`; Pydantic schemas.
4. **Wrap in Tauri** — React shell, `HttpDetectorClient`, Rust sidecar supervisor.
5. **Package** — PyInstaller sidecar + Tauri bundle per platform; CI matrix build.
6. **Add stronger detectors** — perplexity/Binoculars, then a fine-tuned transformer, as new
   adapters behind the existing port (no UI churn).

Ship the thin vertical slice first (existing Naive Bayes end-to-end in the app), then grow
detection quality behind the stable contract.

---

## 16. Decision log

Lightweight ADR entries — append as the project evolves (mirrors `pretty-markdown` §9).

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-07-21 | **Tauri (Rust webview) desktop shell**, not Electron | Small binary, native webview, cross-platform macOS/Linux; matches the sibling project |
| 2026-07-21 | **Backend = Python + FastAPI**, run as a Tauri sidecar; **NestJS rejected** | The entire ML stack is Python; FastAPI keeps API + model in one runtime. NestJS would force a Python worker anyway — more parts, no gain (§3) |
| 2026-07-21 | **Frontend ↔ backend over loopback HTTP/JSON**, not embedded/WASM model | Fault isolation, independent evolution, reuse of the Python research code; contract is the only coupling (§7) |
| 2026-07-21 | **Layered/Clean + Hexagonal on both sides**; Domain framework-free | Detection logic testable without loading TF; add detectors by writing one adapter (§4) |
| 2026-07-21 | **Detectors behind a `Detector` port + `EnsembleDetector`** | Detection science changes fast; make swap/combine cheap and expose per-signal breakdown (§5, §8) |
| 2026-07-21 | **Package Python via PyInstaller as a Tauri `externalBin`** | Single double-click app; no Python install for the user (§10) |
| 2026-07-21 | **`uncertain` verdict band + calibration are first-class** | Detectors generalize poorly across models and are brittle to paraphrase; over-claiming certainty is a real harm (§8) |
| 2026-07-21 | **Sidecar supervised by Rust; per-launch bearer token; loopback-only** | Reliability (restart on crash) + privacy/security for sensitive text (§13, §14) |
| 2026-12-01 | **Inference stays in Python + PyTorch** (MPS on macOS, CPU-only wheel on Linux); Rust inference (`ort`, `candle`) evaluated and **rejected for now** | Performance is the priority. PyTorch was fastest everywhere: GPT-2 23 ms MPS vs candle (no GPT-2) and ORT CoreML 312 ms; ModernBERT 23 ms vs candle Metal 58 ms. Rust wins only cold start and size. Revisit if candle closes the gap ([footprint §8](research-local_footprint.md#8-runtime-spike--rust-vs-python-2026-12-01)) |
| 2026-12-01 | **ONNX Runtime is not the Standard-tier runtime on macOS** | 1.6–4× slower than PyTorch on CPU; the CoreML provider fails (`MLProgram`) or is slower than CPU. The ~800 MB install saving does not justify the speed loss |
| 2026-12-01 | **Model weights live in a configurable `MODELS_DIR`** (dev: external SSD `/Volumes/External SSD/_ai_data`) | Keeps 5+ GB of weights off the system disk. The app must handle the drive being absent (fall back to Lite) |
| 2026-12-01 | **Long documents: `/documents/analyze` (multipart in, server-sent events out)**; `FullScanStrategy` and `SampledEstimateStrategy` in the application layer | Works the same from browser dev and the Tauri webview; per-window results stream so the highlight map fills in live; strategies depend only on ports and are tested with fake detectors |
| 2026-12-01 | **Cascade is off until calibrated** (`cascade.low/high` in `calibration.json` turn it on) | On one demo document the uncalibrated heuristic scored 12 of 38 AI windows below the skip band (small, single-document evidence). Heavy models cost ~0.1 s/window on MPS, so accuracy wins |
| 2026-12-01 | **Quick estimate = stratified PPI + Rogan–Gladen + sequential stopping**; residual variance shrunk toward 0.25 with 4 pseudo-observations | Small strata often show identical samples, whose zero variance made intervals over-confident. With shrinkage, nominal 95 % intervals covered the truth in **88–96 %** of 300 fresh-seed runs over four mixed scenarios (100 % in a fifth with few AI windows). The "≈ 94 %" first recorded here came from the same simulation the constant was chosen on. Intervals are therefore somewhat too narrow; the stopping rule causes part of it |
| 2026-12-01 | **Normalisation and window text match `research/data/pipeline/textnorm.py` exactly** (fuzz-tested) | Calibration thresholds are only valid on identically produced windows. Corrected 2026-12-02: the app used to shorten windows over 512 tokens, which changed 189 of 194 windows on a maths thesis. It no longer does; models truncate, as in the calibration pipeline, so the tail of token-dense windows may go unread |
| 2026-12-02 | **PDF structure comes from fonts and the outline, not characters** | LaTeX maths fonts map `=` to `“` and `∈` to `P`, so a character filter cannot see equations; bookmarks give exact chapters. Patterns are the fallback |
| 2026-12-02 | **"Calibrated" is claimed only when every detector in the fitted fusion can run**; newest calibration is picked by `created`, not by name | A preliminary file was labelled active while TF-IDF was missing, so thresholds met an unrelated score. Names do not sort (`pre-localgen` > `2026.12.0`) |
| 2026-12-02 | **Windows with under half word-like tokens are "not scorable"** and left out of every share | Excludes 0.05 % (test) / 0.14 % (calib) of human calibration windows |
| 2026-12-05 | **Local fine-tuned weights are loaded only when their sha256 matches the calibration** (`detectors.modernbert.model` + `model_sha256`; path must stay inside `MODELS_DIR`) | A calibration is fitted on one set of weights; scoring other weights under it would show fitted thresholds that do not apply. A missing folder or mismatch makes ModernBERT unavailable, so the fusion is incomplete and the report says uncalibrated. Hashing ~600 MB over the USB 2.0 SSD costs ~15 s once per start, in the background loader |
| 2026-12-06 | **Band shares are always raw; Rogan–Gladen only on the whole-document estimate, with ≥ 30 scored passages** | Mixing a corrected likely-AI share with raw uncertain/human shares gave chapters over 100% (4 passages: 92% + 25%). Likely AI + uncertain + likely human now sum to 100% everywhere (chapters show counts, e.g. "3 of 4"); the corrected value is a separate estimate of AI-written passages. Below 30 passages one passage moves it by several points, so it is not shown. "Low confidence" on a high score now says why (near the threshold, or which detectors lean AI vs human) |
| 2026-07-21 | **Training stays in `research/`; app ships versioned artifacts and only infers** | Separate offline training from the request path; reproducible verdicts (§6) |

---

## 17. References

- Sommerville, I. *Software Engineering* — Ch. 6 Architectural Design (layered, client-server,
  repository, MVC); Ch. 10–13 Dependability & Security. Framing for §2, §4, §13, §14.
- [`pretty-markdown/docs/ARCHITECTURE.md`](../../pretty-markdown/docs/ARCHITECTURE.md) — sibling project; source of the layered/hexagonal style and ADR log format.
- [Building Production-Ready Desktop LLM Apps: Tauri, FastAPI, PyInstaller](https://aiechoes.substack.com/p/building-production-ready-desktop)
- [Tauri v2 + Python server sidecar example (dieharders)](https://github.com/dieharders/example-tauri-v2-python-server-sidecar)
- [Tauri v2 + FastAPI sidecar template (AlanSynn)](https://github.com/AlanSynn/vue-tauri-fastapi-sidecar-template)
- [NestJS vs FastAPI 2026 — benchmarks & when to use each](https://emporionsoft.com/nestjs-vs-fastapi-2026/)
- [FastAPI vs. NestJS: choosing the right backend framework](https://medium.com/bb-tutorials-and-thoughts/fastapi-vs-nestjs-choosing-the-right-backend-framework-4297c2fd78e5)
- [Binoculars / BART for AI text detection, PAN 2025](https://ceur-ws.org/Vol-4038/paper_313.pdf)
- [AI-generated Text Detection: binary & multiclass (arXiv 2505.11550)](https://arxiv.org/html/2505.11550v1)
- [Paraphrasing-attack resilience of AI-text detectors (arXiv 2605.14240)](https://arxiv.org/html/2605.14240v1)
