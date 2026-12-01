# Runtime spike: Rust (ort / candle) vs Python (PyTorch / ONNX Runtime)

Results and decision: [`docs/research-local_footprint.md` §8](../../../docs/research-local_footprint.md#8-runtime-spike--rust-vs-python-2026-12-01).

Models are read from `/Volumes/External SSD/_ai_data` (`hf_cache/` and `models/onnx/`); edit `common.py` to change that.

```bash
# Python env: torch, transformers, onnx, onnxscript, onnxruntime, tokenizers
python export.py gpt2                 # -> models/onnx/gpt2-features (features computed in-graph)
python export.py modernbert           # -> models/onnx/modernbert-detector
python bench_py.py gpt2 torch-mps     # gpt2|modernbert|qwen × torch-cpu|torch-mps|ort-cpu|ort-coreml
python ort_tune.py gpt2-features      # ORT thread / CoreML option sweep

cd rs && cargo build --release
export ORT_DYLIB_PATH=.../onnxruntime/capi/libonnxruntime.<ver>.dylib
target/release/runtime-spike ort  <onnx_dir> cpu|coreml gpt2|clf
target/release/runtime-spike bert <hf_snapshot> cpu|metal
target/release/runtime-spike qwen <hf_snapshot> cpu|metal
```
