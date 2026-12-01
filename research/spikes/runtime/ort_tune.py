import os, sys, time, json
from common import OUT, TEXT
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
name = sys.argv[1]; d = os.path.join(OUT, name)
ids = Tokenizer.from_file(os.path.join(d, "tokenizer.json")).encode(TEXT).ids[:512]
inp = np.array([ids], dtype=np.int64); feed = {"input_ids": inp, "attention_mask": np.ones_like(inp)}
def bench(label, providers, threads=0, path="model.onnx"):
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads: so.intra_op_num_threads = threads
    t = time.perf_counter()
    try: s = ort.InferenceSession(os.path.join(d, path), so, providers=providers)
    except Exception as e: print(label, "FAIL", str(e)[:150]); return
    load = time.perf_counter() - t; s.run(None, feed); ts = []
    for _ in range(10):
        t = time.perf_counter(); s.run(None, feed); ts.append(time.perf_counter() - t)
    print(json.dumps(dict(cfg=label, load_s=round(load, 1), median_ms=round(1000*sorted(ts)[5]))))
for n in (4, 8, 10, 14): bench(f"cpu threads={n}", ["CPUExecutionProvider"], n)
for fmt in ("MLProgram", "NeuralNetwork"):
    for cu in ("ALL", "CPUAndGPU"):
        bench(f"coreml {fmt} {cu}", [("CoreMLExecutionProvider", {"ModelFormat": fmt, "MLComputeUnits": cu}), "CPUExecutionProvider"])
