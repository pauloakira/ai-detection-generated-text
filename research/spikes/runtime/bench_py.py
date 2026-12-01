"""python bench_py.py <gpt2|modernbert> <torch-cpu|torch-mps|ort-cpu|ort-coreml>"""
import json, os, resource, sys, time
T0 = time.perf_counter()
from common import OUT, TEXT, LMFeatures, reduce, torch
import numpy as np

which, rt = sys.argv[1], sys.argv[2]
import glob
H = "/Volumes/External SSD/_ai_data/hf_cache/hub/"
d = {"gpt2": os.path.join(OUT, "gpt2-features"), "modernbert": os.path.join(OUT, "modernbert-detector"),
     "qwen": glob.glob(H + "models--Qwen--Qwen2.5-0.5B/snapshots/*")[0]}[which]
from tokenizers import Tokenizer
tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
ids = tok.encode(TEXT).ids[:512]
inp = np.array([ids], dtype=np.int64); mask = np.ones_like(inp)

t = time.perf_counter()
if rt.startswith("torch"):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification
    dev = rt.split("-")[1]; dt = torch.float16 if dev == "mps" else torch.float32
    PAT = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab*"]
    if which == "qwen":
        m = LMFeatures(AutoModelForCausalLM.from_pretrained(d, torch_dtype=dt)).to(dev).eval()
        f = lambda a, b: m(a, b)
    elif which == "gpt2":
        m = LMFeatures(AutoModelForCausalLM.from_pretrained(snapshot_download("openai-community/gpt2", allow_patterns=PAT), torch_dtype=dt)).to(dev).eval()
        f = lambda a, b: m(a, b)
    else:
        mm = AutoModelForSequenceClassification.from_pretrained(snapshot_download("GeorgeDrayson/modernbert-ai-detection", allow_patterns=PAT), torch_dtype=dt).to(dev).eval()
        f = lambda a, b: torch.softmax(mm(input_ids=a, attention_mask=b).logits.float(), -1)
    ti, tm = torch.from_numpy(inp).to(dev), torch.from_numpy(mask).to(dev)
    def run():
        with torch.no_grad():
            o = f(ti, tm).float().cpu().numpy()
        return o
else:
    import onnxruntime as ort
    prov = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if rt == "ort-coreml" else ["CPUExecutionProvider"]
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(d, "model.onnx"), so, providers=prov)
    run = lambda: sess.run(None, {"input_ids": inp, "attention_mask": mask})[0]
load = time.perf_counter() - t
t = time.perf_counter(); out = run(); first = time.perf_counter() - t
ts = []
for _ in range(10):
    t = time.perf_counter(); out = run(); ts.append(time.perf_counter() - t)
res = reduce(out) if which in ("gpt2", "qwen") else dict(probs=[round(float(x), 4) for x in np.asarray(out).reshape(-1)])
print(json.dumps(dict(model=which, runtime=rt, tokens=len(ids), load_s=round(load, 2), first_ms=round(first*1000),
      median_ms=round(1000*sorted(ts)[5]), wall_to_first_s=round(time.perf_counter()-T0-sum(ts), 2),
      peak_rss_MB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), out=res)))
