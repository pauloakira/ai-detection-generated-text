# Local Footprint — Disk, RAM & Latency of the Detection Models

How much disk, memory and time each candidate detector costs on a user's machine, and how
that shapes packaging. Companion to
[`research-detection_methods.md`](research-detection_methods.md) (what to build) and
[`research-software_engineer.md`](research-software_engineer.md) §10 (packaging).

> **How to read this:** rows marked **measured** were run on a real machine (methodology in
> [§7](#7-methodology--caveats)). Rows marked **from files** use the published weight-file sizes
> from Hugging Face; their RAM figures are *estimates* (file size + runtime overhead) and are
> labelled as such. Nothing here measures detection **accuracy**.

---

## 1. Summary

| Tier | What's in it | Disk (installed) | Peak RAM | Latency (~320 tokens) | Runs on |
|------|--------------|------------------|----------|------------------------|---------|
| **Lite** (today) | FastAPI + heuristic + TF-IDF | **~0.2 GB** | < 0.3 GB *(estimate)* | < 10 ms *(estimate)* | anything |
| **Standard** (Phases 1–2) | + GPT-2 features + ModernBERT detector, PyTorch runtime | **~2.3 GB** | **~1.4 GB** CPU, one model at a time | **~0.2 s** CPU · **~0.05 s** MPS | 8 GB laptops |
| ~~Standard-slim~~ (same models, ONNX) | ONNX Runtime instead of PyTorch | ~1.0 GB *(estimate)* | 1.6 GB (GPT-2, CPU) | **1.6–4× slower than PyTorch, see §8; rejected on macOS** | 8 GB laptops |
| **Plus** | Standard, LM upgraded to Qwen2.5-1.5B | ~4.7 GB | **8.3 GB** CPU fp32 · 6.3 GB MPS fp16 | 0.8 s CPU · 0.2 s MPS | 16 GB+ |
| **Power** (opt-in) | Binoculars, Falcon-7B pair, 4-bit GGUF | **~9.3 GB** model files + runtime | **~11–12 GB** *(estimate)* | unmeasured | 16 GB+ (32 GB comfortable) |
| **Power, full precision** | Binoculars, Falcon-7B pair, bf16 | **~27 GB** | **~30 GB** *(estimate)* | unmeasured | 32–64 GB, workstation |

**Bottom line:** Phases 1–2 of the recommended algorithm fit comfortably on an 8 GB laptop
and add ~1–2 GB to the install. Everything 7B-class is an **optional download**, not part of
the installer.

---

## 2. Runtime dependencies (measured)

Installed size added to a fresh virtualenv, macOS arm64, Python 3.13:

| Stack | Installed | Notes |
|-------|-----------|-------|
| `fastapi` + `uvicorn[standard]` + `pydantic` | **26 MB** | today's backend |
| `scikit-learn` + `numpy` + `scipy` + `joblib` | **187 MB** | classical detectors, meta-classifier |
| `onnxruntime` + `tokenizers` + `numpy` | **159 MB** | lean inference runtime (needs ONNX-exported models) |
| `torch` (CPU/MPS build) | **740 MB** | torch itself is 627 MB of it |
| `torch` + `transformers` + `safetensors` + `tokenizers` | **954 MB** | simplest path to every model below |

**Linux trap.** The default `pip install torch` on Linux x86_64 pulls a **514 MB** wheel plus
**~1 GB** of NVIDIA CUDA wheels (cuDNN, NCCL, cuSPARSELt, NVSHMEM, compressed sizes; Triton
on top). The **CPU-only** wheel from `download.pytorch.org/whl/cpu` is **200 MB**. Our
PyInstaller build for Linux must pin the CPU index (or use ONNX Runtime).

---

## 3. Models we would ship (measured)

Apple M3 Max, 36 GB; input = 319–327 tokens; median of 3 runs after a warm-up. RAM is the
process peak, including the Python + PyTorch runtime (~210 MB before any model loads). LM
rows compute **all** Phase-1 features in one pass: perplexity, log-rank, entropy and the
Fast-DetectGPT criterion.

| Model | Role | Params | Disk (one format) | Peak RAM CPU fp32 | Latency CPU | Peak RAM MPS fp16 | Latency MPS | License |
|-------|------|--------|-------------------|-------------------|-------------|-------------------|-------------|---------|
| `distilbert/distilgpt2` | LM features (tiny) | 88M | **339 MB** | 1.2 GB | **65 ms** | — | — | Apache-2.0 |
| `openai-community/gpt2` | LM features | 137M | **529 MB** | 1.4 GB | **106 ms** | 1.1 GB | **26 ms** | MIT |
| `GeorgeDrayson/modernbert-ai-detection` | ready-made encoder detector | 150M | **574 MB** | 0.8 GB | **76 ms** | 1.2 GB | **23 ms** | Apache-2.0 |
| `Qwen/Qwen2.5-0.5B` | stronger LM features | 494M | **953 MB** | 3.7 GB | **250 ms** | 2.3 GB | **80 ms** | Apache-2.0 |
| `Qwen/Qwen2.5-1.5B` | strongest small LM | 1.54B | **2.96 GB** | 8.3 GB | **717 ms** | 6.3 GB | **188 ms** | Apache-2.0 |

What the numbers say:
- **Peak RAM is mostly vocabulary-sized tensors, not weights.** GLTR and Fast-DetectGPT
  features need full-vocabulary log-probabilities at every position (tokens × vocab floats,
  several copies). The GPT-2 process sits at 0.4 GB after loading (weights are memory-mapped),
  then peaks at 1.4 GB during inference.
  Qwen's 152k vocabulary (3× GPT-2's) makes this worse. **Fix:** compute features in chunks
  of positions; the peak then approaches the weight size.
- **Qwen on CPU is loaded as fp32**, which doubles the bf16 checkpoint (1.5B → ~6 GB of
  weights). Loading in bf16, or quantizing, roughly halves it (unmeasured).
- **MPS is 3–4× faster** than CPU on Apple Silicon for every model tested.
- **Download only one format.** A Hugging Face *repo* holds duplicate formats (PyTorch, TF,
  Flax, ONNX…): the `gpt2` repo is **5.2 GB** for a **523 MB** model. Fetch only
  `*.safetensors` + tokenizer/config, as the benchmark did.

---

## 4. Larger models (from files, not run)

Published file sizes; RAM = weights + roughly 1–2 GB of activations/runtime (**estimate**).

| Model | Used by | Params | bf16/fp16 file | 8-bit GGUF | 4-bit GGUF (Q4_K_M) | Est. RAM, 4-bit | License / access |
|-------|---------|--------|----------------|-----------|----------------------|-----------------|------------------|
| GPT-Neo-2.7B | Fast-DetectGPT (paper default) | 2.7B | ~5 GB *(computed; repo ships fp32: 10 GB)* | — | — | — | MIT |
| GPT-J-6B | Fast-DetectGPT sampling (paper) | 6B | ~12 GB *(computed; main branch fp32: 23 GB)* | — | — | — | Apache-2.0 |
| Falcon-7B | Binoculars performer | 7.2B | **13.4 GB** | 7.1 GB | **4.6 GB** | ~6 GB | Apache-2.0 |
| Falcon-7B-Instruct | Binoculars observer | 7.2B | **13.4 GB** | 7.1 GB | **4.6 GB** | ~6 GB | Apache-2.0 |
| Llama-3-8B | Fast-DetectGPT (authors' 2026 pick) | 8.0B | **15.0 GB** | 8.0 GB | **4.6 GB** | ~6 GB | **Llama 3 license, gated** |
| Qwen2.5-1.5B + -Instruct | Binoculars-lite (experimental) | 2 × 1.5B | 2 × 2.9 GB | 2 × 1.8 GB | **2 × 1.0 GB** | ~3–4 GB | Apache-2.0 |

- **Binoculars needs both models resident** (two forward passes per text): 2 × 4.6 GB = **9.3 GB**
  of files at 4-bit, **~27 GB** at bf16.
- **GGUF needs a second runtime** (llama.cpp / `llama-cpp-python`) that can return full-vocabulary
  logits. That's workable, but **nobody has published how 4-bit quantization affects these
  detectors' accuracy**. We would have to validate it before shipping.
- **Llama 3 is gated and licensed.** It can't be fetched without a Hugging Face account and
  license acceptance, and redistribution carries attribution terms. Prefer Apache-2.0 models
  (Falcon, Qwen2.5 ≤ 1.5B) for anything we download automatically.

---

## 5. Hardware tiers

What runs on which user machine (Apple Silicon has unified memory, so "RAM" is also GPU memory).

| User machine | Lite | Standard | Plus | Power (4-bit) | Power (bf16) |
|--------------|:----:|:--------:|:----:|:-------------:|:------------:|
| 8 GB (base MacBook Air, older Linux laptops) | ✅ | ✅ | ⚠️ swaps | ❌ | ❌ |
| 16 GB | ✅ | ✅ | ✅ | ⚠️ tight while other apps run | ❌ |
| 32–36 GB | ✅ | ✅ | ✅ | ✅ | ⚠️ |
| 64 GB+ / discrete GPU ≥ 24 GB | ✅ | ✅ | ✅ | ✅ | ✅ |

The app should read total memory at startup and **only offer packs that fit** (the domain
already has `ModelInfo.loaded`; add a `requirements` field).

---

## 6. Packaging decisions

1. **Installer ships Lite + Standard models.** Roughly **1–2.3 GB** on disk depending on the
   ONNX-vs-PyTorch choice. That keeps the app fully offline from the first launch.
2. **Plus and Power are on-demand "model packs".** The UI shows the exact size and RAM need
   before download. Packs download resumably with checksum verification into the app data
   dir (`~/Library/Application Support/<app>/models`, `$XDG_DATA_HOME/<app>/models`).
   Also support **importing a pack from a file** for air-gapped machines.
   *(Any network fetch is an explicit, user-initiated action; this extends §14 of the
   architecture doc.)*
3. **Store weights as fp16/bf16 safetensors** (half of fp32). Compute in fp32 on CPU only where
   accuracy needs it.
4. ~~Evaluate ONNX Runtime for the Standard tier.~~ **Evaluated in §8 and rejected for macOS.**
   It is 1.6–4× slower than PyTorch, and the CoreML provider doesn't help. The export itself
   worked, with features computed inside the graph.
5. **Linux builds use CPU-only PyTorch** (or ONNX Runtime). Never ship the CUDA wheels by default.
6. **Chunk vocabulary-sized computations** and cap at 512 tokens per window (sliding windows
   for long documents). That bounds peak RAM regardless of input length.
7. **One model loaded at a time on low-RAM machines.** The ensemble runs detectors
   sequentially and can unload between them. The `ModelRepository` decides based on
   available memory.

---

## 7. Methodology & caveats

- **Machine:** Apple M3 Max, 14 cores, 36 GB unified memory, macOS 27.2.
- **Software:** Python 3.13.7, PyTorch 2.15.0, transformers 5.24.1, onnxruntime 1.32.0,
  scikit-learn 1.9.1.
- **Install sizes:** `du` on a fresh virtualenv before/after `pip install`.
- **Model runs:** each model in a **fresh process**; CPU in fp32, MPS in fp16; only
  `*.safetensors` + tokenizer/config downloaded; RSS = `ru_maxrss` (high-water mark,
  includes the ~210 MB Python/PyTorch base); median of 3 timed runs after one warm-up.
  Script: `bench.py` (kept in the session scratchpad; we can move it to `research/` if useful).
- **On MPS**, RSS reflects unified-memory usage, which is the right number for a Mac user.
- **Not measured:** Linux and Intel-Mac performance, PyInstaller/Tauri bundle size, ONNX
  latency, quantized-model behaviour, and 7B-class runtime numbers (only file sizes).
- **The benchmark proves the plumbing works, not that it detects well.** Feature values were
  computed on one repeated paragraph. Accuracy comes from the evaluation gate in the methods
  doc, §5.

---

## 8. Runtime spike — Rust vs Python (2026-12-01)

**Question.** Should inference move from the Python sidecar into the Tauri app (Rust),
running models with `ort` (ONNX Runtime) or `candle` (Hugging Face, Metal GPU)? The rule set
in advance: go Rust only if it stays within ~1.5× of PyTorch on the Apple GPU.

**Answer: no, not now.** PyTorch was the fastest runtime in every configuration tested. Keep
the **Python + PyTorch sidecar** for inference. Code: [`research/spikes/runtime/`](../research/spikes/runtime/).

### Results

Same machine and input as §3 (M3 Max, 319–327 tokens). Values are median warm latency over 10
runs after a warm-up, with the model files already in the page cache. LM rows compute all
Phase-1 features (log-likelihood, log-rank, entropy, Fast-DetectGPT terms). Outputs agree
across runtimes: perplexity to 3–4 decimals, ModernBERT probabilities to 4.

| Model | PyTorch CPU (fp32) | PyTorch MPS (fp16) | ORT CPU, Python | ORT CPU, Rust | ORT CoreML | candle CPU | candle Metal |
|---|---|---|---|---|---|---|---|
| GPT-2 features | **72 ms** | **23 ms** | 117 ms (10 threads) | 275 ms | 312 ms | no GPT-2 in candle | no GPT-2 in candle |
| ModernBERT detector | **71 ms** | **23 ms** | 118 ms | 213 ms | 282 ms | 312 ms | 58 ms (f32) |
| Qwen2.5-0.5B features | **229 ms** | **76 ms** | not exported | not exported | not exported | 678 ms | 100 ms (f16) |

| Other measurement | Python + PyTorch | Rust |
|---|---|---|
| Start to first result (MPS / Metal, files cached) | ~2.3 s | **0.2–0.4 s** (first Metal run ever: ~5 s, compiling GPU kernels) |
| Peak RAM, Qwen2.5-0.5B on GPU | 2.27 GB | 2.23 GB |
| Peak RAM, GPT-2 on ORT CPU | 1.6 GB (Python) | 3.2 GB (Rust) |
| Runtime size | ~954 MB (torch + transformers) | 9 MB binary (+ ~30 MB ORT dylib if used) |

### What the numbers say

- **ONNX Runtime is the slowest path on Apple Silicon.** On CPU it is 1.6× slower than PyTorch
  from Python, and 3–4× slower from Rust. The Rust gap is the same `.dylib` driven through
  `ort` 2.0.0-rc.15; thread count and optimization level did not close it, and the cause was
  not found. The CoreML provider never reached the GPU usefully: the `MLProgram` format fails
  to load, and `NeuralNetwork` runs at 280–310 ms.
- **candle with Metal is the only competitive Rust path.** On Qwen it is 1.3× slower than
  PyTorch, which passes the 1.5× bar. On ModernBERT it is 2.5× slower, which fails: candle's
  ModernBERT mixes f16 and f32 and only runs in f32. candle has **no GPT-2**, our Phase-1
  default, so using it would mean porting the model.
- **Rust's real wins are cold start and size**, not throughput. Cold start matters once per
  app launch. A warm sidecar that loads models in the background at launch hides most of it.
- **Batching helps, but less than hoped** (measured in §9): 1.3× on MPS and 1.4× on CPU
  going from 1 to 32 windows per forward pass. It does not change the runtime decision.

**Revisit when:** candle gains a GPT-2 implementation, or fixes ModernBERT in f16, or the
Phase-3 7B models make cold start and RAM dominate. The `Detector` port makes a Rust/candle
adapter a contained change.

### Model storage on the external SSD

Models live on `/Volumes/External SSD/_ai_data` (HFS+, 931 GB, ~777 GB free):

```
_ai_data/
├── hf_cache/hub/       # Hugging Face downloads (safetensors + tokenizer/config only)
└── models/onnx/        # spike exports: gpt2-features (476 MB), modernbert-detector (574 MB)
```

**⚠️ The SSD is connected at USB 2.0 speed.** The bridge (VIA/VLI 0x0715, a USB 3.1 Gen 2
part) linked at **480 Mb/s**. A read that bypassed the page cache measured **36 MB/s**:
2.88 GiB in 83 s. That explains the 13–18 s first loads seen during the spike. At that speed
a cold load takes about:

| Model files | Cold load at 36 MB/s | At ~400 MB/s (USB 3 / USB-C, *estimate*) |
|---|---|---|
| GPT-2 (0.5 GB) | ~14 s | ~1.3 s |
| Qwen2.5-1.5B (2.9 GB) | ~83 s | ~7 s |
| Binoculars pair, 4-bit (9.3 GB) | ~4.4 min | ~24 s |

Fix: plug the SSD straight into a Mac USB-C/Thunderbolt port with a USB 3.1+ cable. The
"USB 2.0 BILLBOARD" device on the same bus suggests a USB-C adapter or hub negotiating
USB 2.0. Once a model is in the page cache, the drive speed no longer matters until
memory pressure evicts it.

**App requirements:**
- The models directory is configurable (`MODELS_DIR`), defaulting to the app-data folder.
  Paths must be quoted, because "External SSD" contains a space.
- If the drive is missing, the app falls back to the Lite tier and says so.
- Load models at launch in the background, so the first analysis doesn't pay the cold read.

---

## 9. Batch size vs latency — GPT-2 feature detector (2026-12-01)

**Question.** How much does scoring several ~400-word windows per forward pass speed up the
`LMFeaturesDetector`, and what does it cost in memory?

**Setup.** M3 Max, PyTorch 2.15 / transformers 5.25, the app's own
`LMFeaturesDetector.analyze_batch` (all four features, vocabulary-sized tensors computed in
chunks of 1 024 token positions). Input: 32 windows of 400 words cut from `docs/*.md`, each
truncated to 512 tokens. Median of 3 timed runs after one warm-up per batch size; model files
in the page cache. Script: `backend/scripts/bench_batch.py`.

| Batch | MPS fp16, ms/window | MPS windows/s | CPU fp32, ms/window | CPU windows/s | CPU peak RSS* |
|---|---|---|---|---|---|
| 1 | 34.8 | 28.8 | 118.7 | 8.4 | 1.7 GB |
| 2 | 31.7 | 31.5 | 94.9 | 10.5 | 3.1 GB |
| 4 | 29.1 | 34.3 | 91.8 | 10.9 | 3.8 GB |
| 8 | 28.3 | 35.3 | 90.4 | 11.1 | 4.2 GB |
| 16 | 27.3 | 36.6 | 87.8 | 11.4 | 5.2 GB |
| 32 | 26.7 | 37.4 | 86.7 | 11.5 | 6.1 GB |

\* Peak resident memory of the whole process, cumulative over the run (it never goes
down), so each row is an upper bound for that batch size. MPS peak RSS stayed at 1.1 GB
(GPU memory is not counted in RSS).

**What the numbers say**

- Batching gains are modest: **1.30× on MPS** and **1.37× on CPU** from batch 1 to 32;
  most of it is reached by batch 4–8. A single 512-token window already keeps the GPU busy.
- On CPU, memory grows with batch size (fp32 activations), for a 4 % gain past batch 4.
- **Default: `INFERENCE_BATCH=8`.** On a CPU-only machine with ≤ 8 GB RAM, use 4.
- Per-window cost at 512 tokens is ~28 ms MPS / ~90 ms CPU, a little above §3/§8's
  23 / 72 ms because those inputs were ~320 tokens.
- One-off cold load of GPT-2 from the external SSD (USB 2.0) took 43 s on MPS and 17 s on CPU
  (page cache warm for the second run). The app loads models in a background thread at
  startup, answers on the Lite tier meanwhile, and `/models/status` reports progress.

**End-to-end, real documents** (same machine, MPS, both GPT-2 and ModernBERT on every
window, uncalibrated defaults; DOCX assembled from peS2o human papers and RAID/DetectRL AI
text, 40 k words, 8 chapters, 122 windows):

| Mode | Windows fully scored | Wall time | Result |
|---|---|---|---|
| Full scan | 122 / 122 | 13.6 s | 20.5 % flagged, 32.8 % uncertain |
| Quick estimate (target ±5 %) | 91 / 122 | 9.7 s | 20.0 % ± 4.1 % flagged, 37 % uncertain |

The quick estimate saves little on a 122-window document because the interval only narrows
to ±5 % after most windows are sampled. On a full thesis (~340 windows) the same target needs
a smaller share; the saving grows with document length. Throughput end to end (~110 ms per
window for both models plus tokenisation and the heuristic) is below the sum of the
per-model numbers above; profiling that is a follow-up.

