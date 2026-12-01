import os
os.environ.setdefault("HF_HOME", "/Volumes/External SSD/_ai_data/hf_cache")
os.environ["HF_HUB_CACHE"] = "/Volumes/External SSD/_ai_data/hf_cache/hub"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch

OUT = "/Volumes/External SSD/_ai_data/models/onnx"
TEXT = (
    "Large language models have changed how people write, study and work. "
    "They can draft emails, summarize long reports, and explain difficult topics in "
    "plain language. However, their fluency also raises concerns about academic "
    "integrity, misinformation, and the erosion of trust in online content. "
) * 6


class LMFeatures(torch.nn.Module):
    """Wrap a causal LM so the full-vocabulary maths stays inside the graph.

    Output: [T-1, 5] per position = (log-lik, log-rank, entropy, mean_ref, var_ref).
    Only ~T*5 floats leave the runtime instead of T*vocab logits.
    """

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, input_ids, attention_mask):
        logits = self.lm(input_ids=input_ids, attention_mask=attention_mask).logits[0, :-1].float()
        labels = input_ids[0, 1:]
        lp = torch.log_softmax(logits, -1)
        ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        rank = (lp > ll.unsqueeze(-1)).sum(-1).float() + 1.0
        p = lp.exp()
        mean_ref = (p * lp).sum(-1)
        entropy = -mean_ref
        var_ref = (p * lp.square()).sum(-1) - mean_ref.square()
        return torch.stack([ll, torch.log(rank), entropy, mean_ref, var_ref], -1)


def reduce(feats):
    """Per-window summary, identical in every runtime."""
    import numpy as np
    f = np.asarray(feats, dtype=np.float64)
    ll, lr, ent, mu, var = f.T
    return dict(
        ppl=float(np.exp(-ll.mean())),
        log_rank=float(lr.mean()),
        entropy=float(ent.mean()),
        fastdetect_crit=float((ll.sum() - mu.sum()) / np.sqrt(var.sum())),
    )
