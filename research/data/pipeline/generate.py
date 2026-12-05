"""Step 1c: generate long-form academic AI text locally, paired with peS2o papers.

Benchmark AI text is mostly 90-300 words; thesis windows are 400 words. Without long AI
text, window length would leak the label. Each generation is prompted with the title and
abstract of a real (pre-2022, human) peS2o paper and inherits that paper's group_id, so the
human paper and its AI counterpart always land in the same split.

    python -m pipeline.generate qwen --n 1800       # training generator (all splits)
    python -m pipeline.generate phi  --n 600        # held-out generator (test-side papers only)

Output: DATASETS/raw/localgen_<key>.parquet (resumable; rows are appended per batch).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .paths import DOCS, RAW, ensure_dirs, setup_hf_env
from .splits import base_split, UNSEEN_FIELDS

MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-instruct"),
    "phi": ("microsoft/Phi-3.5-mini-instruct", "phi-3.5-mini-instruct"),
}
SECTIONS = ["introduction", "literature review", "discussion", "methodology", "background",
            "conclusion"]
VENUES = ["a research paper", "a doctoral thesis chapter", "a master's thesis",
          "a journal article"]


def make_prompt(title: str, abstract: str, rng: np.random.Generator) -> tuple[str, str]:
    sec, venue = rng.choice(SECTIONS), rng.choice(VENUES)
    cite = rng.random() < 0.5
    style = ("Cite prior work with bracketed numbers such as [4] or [7, 12] where natural. "
             if cite else "")
    msg = (f"You are writing the {sec} section of {venue} titled \"{title}\".\n\n"
           f"Abstract: {abstract}\n\n"
           f"Write about 550 words of continuous, formal academic prose for this section. "
           f"{style}Do not use headings, bullet points, lists or markdown. "
           f"Output only the section text.")
    return msg, f"{sec}|{venue}|cite={int(cite)}"


def pick_papers(n: int, held_out_only: bool, seed: int) -> pd.DataFrame:
    d = pd.read_parquet(DOCS / "pes2o.parquet", columns=["doc_id", "group_id", "domain", "text"])
    d["split"] = d.group_id.map(base_split)
    if held_out_only:
        d = d[(d.split == "test") | d.domain.isin(UNSEEN_FIELDS)]
    paras = d.text.str.split("\n\n")
    d["title"] = paras.str[0].str.strip()
    d["abstract"] = paras.str[1].str.strip()
    d = d[(d.title.str.len().between(15, 300)) & (d.abstract.str.split().str.len() >= 60)]
    d["abstract"] = d.abstract.str.split().str[:350].str.join(" ")
    return d.sample(min(n, len(d)), random_state=seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=800)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    setup_hf_env(offline=True)
    ensure_dirs()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import json

    from .paths import MANIFESTS

    _, key = MODELS[a.model]
    repo = json.loads((MANIFESTS / "downloads.json").read_text())[f"gen_{key}"]["local"]
    out = RAW / f"localgen_{key}.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame()
    papers = pick_papers(a.n, held_out_only=(a.model == "phi"), seed=a.seed)
    if len(done):
        papers = papers[~papers.doc_id.isin(done.paper_id)]
    print(f"[gen] {key}: {len(papers)} papers to do, {len(done)} done", flush=True)

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if dev == "mps" else torch.float32
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype).to(dev).eval()
    rng = np.random.default_rng(a.seed + len(done))
    rows = done.to_dict("records")
    for b in range(0, len(papers), a.batch):
        chunk = papers.iloc[b : b + a.batch]
        prompts, tags = zip(*(make_prompt(t, ab, rng) for t, ab in zip(chunk.title, chunk.abstract)))
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in prompts]
        enc = tok(chats, return_tensors="pt", padding=True).to(dev)
        temp = float(rng.choice([0.7, 0.9, 1.0]))
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True,
                                 temperature=temp, top_p=0.95, repetition_penalty=1.05,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ntok = int((gen[:, enc["input_ids"].shape[1]:] != tok.pad_token_id).sum())
        for (_, p), text, tag in zip(chunk.iterrows(), texts, tags):
            rows.append({"paper_id": p.doc_id, "group_id": p.group_id, "domain": p.domain,
                         "generator": key, "prompt_tag": tag, "temperature": temp,
                         "text": text.strip()})
        pd.DataFrame(rows).to_parquet(out, index=False)
        dt = time.time() - t0
        print(f"[gen] {key} {b + len(chunk)}/{len(papers)}  {ntok / dt:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
