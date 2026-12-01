import os, shutil, sys
from common import OUT, TEXT, LMFeatures, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

PAT = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab*"]
which = sys.argv[1]
if which == "gpt2":
    mid, name = "openai-community/gpt2", "gpt2-features"
    path = snapshot_download(mid, allow_patterns=PAT)
    tok = AutoTokenizer.from_pretrained(path)
    model = LMFeatures(AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval())
    outs = ["features"]
else:
    mid, name = "GeorgeDrayson/modernbert-ai-detection", "modernbert-detector"
    path = snapshot_download(mid, allow_patterns=PAT)
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float32).eval()

    class Clf(torch.nn.Module):
        def __init__(s, m): super().__init__(); s.m = m
        def forward(s, input_ids, attention_mask):
            return torch.softmax(s.m(input_ids=input_ids, attention_mask=attention_mask).logits.float(), -1)
    model, outs = Clf(m), ["probs"]

enc = tok(TEXT, return_tensors="pt", truncation=True, max_length=512)
d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
seq = torch.export.Dim("seq", min=2, max=512)
torch.onnx.export(
    model, (enc["input_ids"], enc["attention_mask"]), os.path.join(d, "model.onnx"),
    input_names=["input_ids", "attention_mask"], output_names=outs,
    dynamic_shapes={"input_ids": {1: seq}, "attention_mask": {1: seq}},
    dynamo=True, external_data=False, opset_version=18,
)
shutil.copy(os.path.join(path, "tokenizer.json"), d)
print("exported", name, os.path.getsize(os.path.join(d, "model.onnx")) // 2**20, "MB")
