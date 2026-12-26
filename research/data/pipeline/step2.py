"""Step 2: training texts made the way the benchmarks make theirs (docs sections 14.3 and 14.9).

    python -m pipeline.step2 candidates            # free: unused dated peS2o abstracts
    modal run -m pipeline.step2_modal --mode check ...      # drops near-duplicates of benchmark texts
    python -m pipeline.step2 plan                  # free: papers and paid calls -> tasks.parquet
    python -m pipeline.step2 run --pay [--limit N] # PAID (Poe), resumable, stops itself at --cap
    python -m pipeline.step2 derive                # free: texts to translate / edit, mixed texts
    modal run -m pipeline.step2_modal --mode translate ...  # back-translation, small edits
    python -m pipeline.step2 build                 # free: training sets P and Q, calibration polish
    python -m pipeline.step2 report --out reports/step2_choose

The label says who wrote the content. Every edit is made on a human abstract and on an AI abstract
of the same paper with the same tool, so the edit says nothing about the label. (Mixed text is the
exception: AI text with a quarter human sentences, as in DetectRL.) Sent to Poe: titles and
abstracts of open-access peS2o papers dated up to 2021, and the AI abstracts made from them.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .paths import DATASETS, DOCS
from .splits import UNSEEN_FIELDS, base_split

OUT = DATASETS / "step2"
SEED = 51
CUTOFF = "2021-12-31"
# 2026-12-20 pilot: mistral-7b-v0.3 answered HTTP 500 and gemini-3.8-flash billed hidden reasoning
# (up to 1,932 points for one call); llama-4-maverick and gemma-4-26b took their places
MODELS = ["gpt-4o-mini", "llama-3.3-70b", "llama-4-maverick", "claude-haiku-5.5",
          "gemma-4-26b-a4b", "gpt-5.4-mini"]
MODEL_OPTS = {"claude-haiku-5.5": {"reasoning_effort": "minimal"}}
N_TRAIN, N_CAL, RESERVE = 1000, 400, 1.15
# the benchmarks' academic texts are mostly arXiv: 40 % from these fields, the rest from all others
ARXIV_LIKE, ARXIV_SHARE = {"computer_science", "physics", "mathematics", "engineering"}, 0.40
MIN_SIM = 0.4                       # below this a "polish" is a rewrite: left out, both labels
APPROVED = 150_000
CAP, CHECK_EVERY = 144_000, 24      # self-stop below the approved cap
N_BT, EDITS, MIXED = 500, (500, 800), (300, 700)   # paper positions used by each free job
POLISHED_CAL_MAX = 0.05
PASS_POLISHED, PASS_GAIN = 0.05, 0.03

GEN = ["Given the academic article title, write an academic article abstract with {n} sentences.\n"
       "Title: {title}\nAbstract:",
       "Write the abstract for the academic paper titled \"{title}\". Output only the abstract.",
       "Write an abstract of about {w} words for a paper called \"{title}\". Output only the "
       "abstract."]
POLISH = ["Given the article abstract, polish the writing to meet the academic abstract style with "
          "{n} sentences, improve the spelling, grammar, clarity, concision and overall "
          "readability. Output only the polished abstract.\nAbstract: {src}",
          "Polish this abstract for submission to a journal. Improve clarity, flow and grammar, and "
          "keep the content. Return only the polished abstract.\n\n{src}",
          "I am not a native English speaker. Please improve the English of my abstract so that it "
          "reads like a published paper. Output only the abstract.\n\n{src}",
          "Edit the following abstract to make it clearer and more concise, in formal academic "
          "English, about {n} sentences long. Output only the abstract.\n\n{src}"]


def _h(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", text.strip()) if s]


# ------------------------------------------------------------------------------ sources
def candidates(out=None, n_train: int = N_TRAIN, n_cal: int = N_CAL, seed: int = SEED,
               exclude: frozenset = frozenset(), splits: dict | None = None,
               arxiv_share: float = ARXIV_SHARE, fill: bool = False) -> None:
    """splits: papers wanted per split, e.g. {"test": 160}; default train and calib."""
    from .extract import _local
    from .lang import is_english

    out = out or OUT
    have = set().union(*(pd.read_parquet(DOCS / f).id.astype(str)
                         for f in ("pes2o_meta.parquet", "pes2o_x_meta.parquet"))) | set(exclude)
    rows = []
    for path in _local("pes2o"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                m = r.get("metadata") or {}
                c = str(r.get("created") or m.get("created") or "")[:10]
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", c) or not "1900" <= c <= CUTOFF \
                        or str(r["id"]) in have:
                    continue
                p = r["text"].split("\n\n")
                if len(p) < 3:
                    continue
                f = (m.get("s2fieldsofstudy") or m.get("extfieldsofstudy") or ["unknown"])[0]
                rows.append((str(r["id"]), int(c[:4]), str(f).lower().replace(" ", "_"),
                             p[0].strip(), re.sub(r"\s+", " ", p[1]).strip()))
    d = pd.DataFrame(rows, columns=["id", "year", "field", "title", "abstract"]).drop_duplicates("id")
    d["group_id"] = "pes2o:" + d.id
    d["split"] = d.group_id.map(base_split)
    n = d.abstract.str.split().str.len()
    letters = d.abstract.map(lambda t: sum(c.isalpha() for c in t) / max(len(t), 1))
    d = d[n.between(80, 350) & d.title.str.len().between(20, 300) & (letters >= 0.75)
          & d.abstract.str.contains(r"[.!?)]$") & (d.abstract.map(sentences).map(len) >= 3)
          & d.split.isin(list(splits or ("train", "calib")))
          & ~("pes2o:" + d.field).isin(UNSEEN_FIELDS)]
    d = d.sample(frac=1.0, random_state=seed)
    parts = []
    for split, k in (splits or {"train": n_train, "calib": n_cal}).items():
        k = int(k * RESERVE)
        g, ka = d[d.split == split], int(round(k * arxiv_share))
        a = g.field.isin(ARXIV_LIKE)
        got = []
        for s, m in ((g[a], ka), (g[~a], k - ka)):
            s = s.head(6 * m)                 # language check on a few, not on all
            got.append(s[s.title.map(is_english) & s.abstract.map(is_english)].head(m))
        short = k - sum(map(len, got))
        if fill and short > 0:                # too few arXiv-like papers: other fields fill in
            s = g[~a & ~g.id.isin(set(pd.concat(got).id))].head(6 * short)
            if len(s):
                got.append(s[s.title.map(is_english).astype(bool)
                             & s.abstract.map(is_english).astype(bool)].head(short))
        parts += got
    c = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    c.to_parquet(out / "candidates.parquet", index=False)
    print(f"[step2] {len(d)} usable; kept {c.split.value_counts().to_dict()}; fields "
          f"{c.field.value_counts().head(8).to_dict()}")


def plan() -> pd.DataFrame:
    c = pd.read_parquet(OUT / "candidates.parquet")
    bad = set(pd.read_parquet(OUT / "overlap.parquet").id)
    c = c[~c.id.isin(bad)]
    c = pd.concat([c[c.split == "train"].head(N_TRAIN), c[c.split == "calib"].head(N_CAL)])
    c["pos"] = c.groupby("split").cumcount()
    assert (c.split == "train").sum() == N_TRAIN and (c.split == "calib").sum() == N_CAL
    c.to_parquet(OUT / "papers.parquet", index=False)
    k, t = len(MODELS), []
    for r in c.itertuples():
        gen, pol = MODELS[r.pos % k], MODELS[(r.pos + r.pos // k) % k]   # every pair equally often
        if r.split == "train":
            t.append((r.id, "gen", gen))
            t.append((r.id, "polish_ai", pol))
        t.append((r.id, "polish_human", pol))
    t = pd.DataFrame(t, columns=["id", "kind", "model"])
    t["task_id"] = t.id + "|" + t.kind
    t = t.merge(c[["id", "split", "pos", "title", "abstract"]], on="id")
    t.to_parquet(OUT / "tasks.parquet", index=False)
    print(t.groupby(["split", "kind", "model"]).size().unstack(fill_value=0).to_string())
    return t


def message(kind: str, id_: str, title: str, abstract: str, src: str) -> tuple[str, int, float]:
    """(prompt, prompt number, temperature). The two polishes of a paper share prompt and
    temperature."""
    h = _h(SEED, id_, "gen" if kind == "gen" else "polish")
    temp = [0.7, 1.0][h // 100 % 2]
    if kind == "gen":
        i = h % len(GEN)
        return GEN[i].format(n=len(sentences(abstract)), w=round(len(abstract.split()), -1),
                             title=title), i, temp
    i = 0 if h % 2 == 0 else 1 + h // 2 % 3         # DetectRL's prompt for half
    return POLISH[i].format(n=len(sentences(src)), src=src), i, temp


def clean(text: str) -> str:
    """Chat wrapping off: markdown, a lead-in line, an "Abstract:" label, closing remarks."""
    from .extract import strip_md

    t = strip_md(pd.Series([text])).iloc[0].strip()
    ps = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z])", t) if p.strip()]
    lead = r"(?i)^(sure|certainly|of course|here('s| is)|below is|polished|revised|abstract|title)\b"
    while len(ps) > 1 and re.match(lead, ps[0]) and (
            ps[0].endswith(":") or len(ps[0].split()) <= 3):
        ps = ps[1:]
    tail = (r"(?i)^(note|changes|key (changes|improvements)|i (have|hope|made|kept)|let me know|"
            r"this (version|revision)|would you|if you|feel free|keywords?)\b")
    for i, p in enumerate(ps):
        if i and re.match(tail, p):
            ps = ps[:i]
            break
    t = re.sub(r"\s+", " ", " ".join(ps)).strip()
    t = re.sub(r"(?i)^(sure|certainly|of course)[^:.!]{0,80}[:.!]\s*", "", t)
    t = re.sub(r"(?i)^here('s| is)[^:]{0,120}:\s*", "", t)
    t = re.sub(r"^(?:Title: )?[^.]{10,250}? Abstract: ", "", t)        # the title repeated first
    return re.sub(r"(?i)^(polished |revised )?abstract\s*[:.\-]\s*", "", t).strip(" \"")


# ------------------------------------------------------------------------------ run (paid)
def _log() -> pd.DataFrame:
    f = OUT / "generations.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return pd.DataFrame(rows, columns=["task_id", "kind", "id", "model", "prompt", "temperature",
                                       "text", "usage", "generated_at"]
                        ).drop_duplicates("task_id", keep="last")


def run(limit: int | None, cap: int, workers: int) -> None:
    from .generate_api import balance, call, provider

    prov, base, key = provider()
    if prov != "poe":
        sys.exit("The cap is only enforceable on Poe.")
    ledger = OUT / "ledger.json"
    now = balance(prov, key)
    if not ledger.exists():
        ledger.write_text(json.dumps({"start_balance": now, "cap": cap, "started":
                                      datetime.now(timezone.utc).isoformat()}))
    start = json.loads(ledger.read_text())["start_balance"]
    stop, lock, errs = threading.Event(), threading.Lock(), []

    def one(r, src: str) -> None:
        if stop.is_set():
            return
        msg, i, temp = message(r.kind, r.id, r.title, r.abstract, src)
        try:
            a = call(f"{base}/chat/completions", key, {
                "model": r.model, "messages": [{"role": "user", "content": msg}],
                "max_tokens": 3500, "temperature": temp, **MODEL_OPTS.get(r.model, {})})
            c = a["choices"][0]
            text = (c["message"].get("content") or "").strip()
            if c.get("finish_reason") not in ("stop", None) or not text:
                raise RuntimeError(f"finish_reason={c.get('finish_reason')}")
        except Exception as e:  # noqa: BLE001 - one failed text must not lose the rest
            with lock:
                errs.append(f"{r.kind}/{r.model}: {str(e)[:120]}")
                if len(errs) >= 120:
                    stop.set()
            return
        row = {"task_id": r.task_id, "kind": r.kind, "id": r.id, "model": r.model, "prompt": i,
               "temperature": temp, "text": text, "usage": a.get("usage"),
               "generated_at": datetime.now(timezone.utc).isoformat()}
        with lock, (OUT / "generations.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    t = pd.read_parquet(OUT / "tasks.parquet")
    if limit:
        t = t[t.pos < limit]
    print(f"[step2] {len(t)} calls planned; spent so far {start - now}; stops at {cap}", flush=True)
    # AI abstracts first: the AI polishes start from them. If the cap is hit, pairs are lost last.
    for kinds in (["gen"], ["polish_human", "polish_ai"]):
        g = _log().set_index("task_id").text
        todo = []
        for r in t[t.kind.isin(kinds) & ~t.task_id.isin(g.index)].sort_values("pos").itertuples():
            src = g.get(f"{r.id}|gen") if r.kind == "polish_ai" else r.abstract
            src = clean(src) if r.kind == "polish_ai" and src else src
            if src:
                todo.append((r, src))
        for i in range(0, len(todo), CHECK_EVERY):
            if start - now >= cap or stop.is_set():
                print(f"[step2] STOP: spent {start - now}, errors {errs[-3:]}", flush=True)
                return
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda a: one(*a), todo[i:i + CHECK_EVERY]))
            now = balance(prov, key)
            print(f"[step2] {kinds[0]} {min(i + CHECK_EVERY, len(todo))}/{len(todo)} spent "
                  f"{start - now} errors {len(errs)}", flush=True)
    print(f"[step2] RUN FINISHED spent {start - now}; errors {len(errs)} {errs[:4]}", flush=True)


# ------------------------------------------------------------------------------ free texts
def mix_human(ai: str, human: str, rng: np.random.Generator) -> str:
    """AI text with a quarter of its sentences swapped for sentences of the human abstract."""
    a, h = sentences(ai), sentences(human)
    k = min(max(1, round(len(a) / 4)), len(h))
    at = np.sort(rng.choice(len(a), k, replace=False))
    for i, j in zip(at, np.sort(rng.choice(len(h), k, replace=False))):
        a[i] = h[j]
    return " ".join(a)


def texts() -> pd.DataFrame:
    """Every usable text so far: id, split, pos, kind, label, text, sim, model."""
    from .academic2 import similarity

    p = pd.read_parquet(OUT / "papers.parquet").set_index("id")
    g = _log()
    g["text"] = g.text.map(clean)
    gen = g[g.kind == "gen"].set_index("id").text
    rows = [(i, r.split, r.pos, "original", 0, r.abstract, np.nan, "") for i, r in p.iterrows()
            if r.split == "train"]
    for r in g.itertuples():
        src = {"polish_human": p.abstract.get(r.id), "polish_ai": gen.get(r.id)}.get(r.kind)
        rows.append((r.id, p.split[r.id], p.pos[r.id], r.kind, int(r.kind != "polish_human"),
                     r.text, similarity(r.text, src) if src else np.nan, r.model))
    d = pd.DataFrame(rows, columns=["id", "split", "pos", "kind", "label", "text", "sim", "model"])
    n, odd = d.text.str.split().str.len(), d.text.str.contains(
        r"(?i)\b(?:as an ai|i cannot|i can't|please provide|\[your|\[insert)\b", regex=True)
    ok = (n >= 40) & ~odd & ~(d.sim < MIN_SIM)
    print(f"[step2] kept {ok.sum()}/{len(d)}; dropped short {(n < 40).sum()}, chat {odd.sum()}, "
          f"similarity < {MIN_SIM}: {d[d.sim < MIN_SIM].kind.value_counts().to_dict()}")
    d = d[ok]
    # a polish is kept for training only with its twin: the same paper's other text, same tool
    pol = d.kind.str.startswith("polish") & (d.split == "train")
    alone = pol & (d[pol].groupby("id").kind.transform("nunique").reindex(d.index) < 2)
    print(f"[step2] polishes left without their twin, dropped: {int(alone.sum())}")
    return d[~alone].reset_index(drop=True)


def derive() -> None:
    d = texts()
    print(d.groupby(["split", "kind"]).agg(n=("id", "size"), sim=("sim", "median"),
          words=("text", lambda t: t.str.split().str.len().median())).to_string())
    d.to_parquet(OUT / "texts.parquet", index=False)
    t = d[(d.split == "train") & d.kind.isin(["original", "gen"])]
    both = t.groupby("id").kind.transform("nunique") == 2
    t = t[both]
    bt = t[t.pos < N_BT].assign(job=lambda x: np.where(x.pos % 2 == 0, "madlad", "opus"))
    ed = t[t.pos.between(EDITS[0], EDITS[1] - 1)].assign(
        job=lambda x: np.array(["char", "word", "both"])[x.pos % 3])
    pd.concat([bt, ed])[["id", "label", "job", "text"]].to_parquet(OUT / "to_modal.parquet",
                                                                   index=False)
    w = t[t.pos.between(MIXED[0], MIXED[1] - 1)].pivot(index="id", columns="kind", values="text")
    mx = pd.DataFrame({"id": w.index, "label": 1, "job": "mixed", "text": [
        mix_human(a, h, np.random.default_rng(_h(SEED, i, "mix")))
        for i, a, h in zip(w.index, w.gen, w.original)]})
    mx.to_parquet(OUT / "mixed.parquet", index=False)
    print(f"[step2] to Modal {len(bt)} translations, {len(ed)} edits; mixed {len(mx)}")


def build() -> None:
    """P = finetune_reduced (the live model's data) + new texts; Q = finetune2_norewrite + new."""
    from .academic2 import similarity
    from .textnorm import normalise, windows

    t = pd.read_parquet(OUT / "texts.parquet")
    m = pd.read_parquet(OUT / "from_modal.parquet")
    # OPUS leaves its tokeniser's spaces ("Earth ' s")
    m["text"] = m.text.str.replace(r"(?<=\w) ?' ?(s|t|re|ve|ll|d)\b", r"'\1", regex=True)
    src = pd.read_parquet(OUT / "to_modal.parquet").set_index(["id", "label"]).text
    m["sim"] = [similarity(x, src[(i, y)]) for x, i, y in zip(m.text, m.id, m.label)]
    print(m.groupby(["job", "label"]).sim.describe()[["count", "25%", "50%", "75%"]].to_string())
    # a broken translation (empty, looping) is dropped for the human and the AI text alike
    n = m.text.str.split().str.len()
    bad = set(m.id[(n < 30) | (m.sim < 0.15)])
    m = m[~m.id.isin(bad)]
    new = pd.concat([t[t.split == "train"][["id", "kind", "label", "text"]],
                     m.rename(columns={"job": "kind"})[["id", "kind", "label", "text"]],
                     pd.read_parquet(OUT / "mixed.parquet").rename(columns={"job": "kind"})])

    def win(d: pd.DataFrame, name: str) -> pd.DataFrame:
        rows = [(f"{name}:{r.kind}:{r.label}:{r.id}#{w.index}", r.label, w.text)
                for r in d.itertuples() for w in windows(normalise(r.text), already_normalised=True)]
        return pd.DataFrame(rows, columns=["win_id", "label", "text"])

    w = win(new, "step2").assign(role="ft")
    assert w.win_id.is_unique
    print(f"[step2] dropped {len(bad)} papers' broken edits; new texts by kind and label:")
    print(pd.crosstab(new.kind, new.label).to_string())
    for name, base in (("step2_p", "finetune_reduced"), ("step2_q", "finetune2_norewrite")):
        b = pd.read_parquet(DATASETS / base / "ft_data.parquet")
        o = pd.concat([b, w[b.columns]], ignore_index=True)
        (DATASETS / name).mkdir(exist_ok=True)
        o.to_parquet(DATASETS / name / "ft_data.parquet", index=False)
        f = o[o.role == "ft"]
        print(f"[step2] {name}: {len(f)} windows, {100 * f.label.mean():.1f} % AI")
    c = win(t[(t.split == "calib") & (t.kind == "polish_human")], "step2cal")
    c.assign(part="calp")[["win_id", "part", "text"]].to_parquet(OUT / "extra_windows.parquet",
                                                                index=False)
    print(f"[step2] calibration polish: {len(c)} windows")


# ------------------------------------------------------------------------------ report
def passes(r: dict, live: dict) -> bool:
    return r["polished@1"] <= PASS_POLISHED and r["edited_ai@1"] - live["edited_ai@1"] >= PASS_GAIN


def pick(R: dict) -> str | None:
    ok = [k for k in R if k != "A" and passes(R[k], R["A"])]
    return max(ok, key=lambda k: R[k]["edited_ai@1"]) if ok else None


def measure(names: list[str], live_rule: tuple = ("A",)) -> tuple[dict, pd.DataFrame]:
    """Every number of the choosing part for the live model A and `names`. Models in
    `live_rule` keep the live model's thresholds (no polished-calibration limit)."""
    from .robust import SCORES, cal_table, calibrate, live_bench, measures, text_scores
    from .stage1 import EDITED, HUMAN
    from .train import threshold_at_fpr

    cal, B, S, T, R = cal_table(), live_bench("choose"), {}, {}, {}
    for n in ["A", *names]:
        c = calibrate(cal, pd.read_parquet(SCORES / n / "cal.parquet").set_index("key").logit)
        cp = c["fused"](pd.read_parquet(SCORES / n / "calp.parquet").logit.values)
        th = dict(c["thresholds"])
        plain = th[0.01]
        if n not in live_rule:  # the live model keeps its own rule
            th[0.01] = max(plain, threshold_at_fpr(cp, POLISHED_CAL_MAX))
            th[0.05] = min(th[0.05], th[0.01])
        x = pd.read_parquet(SCORES / n / "dev.parquet")
        S[n] = pd.Series(c["fused"](x.logit.values)).groupby(
            x.key.str.rsplit("|", n=1).str[0].values).mean()
        T[n] = th
        ch = text_scores(pd.read_parquet(SCORES / n / "choose.parquet"), c["fused"])
        V = {b: B[b].assign(fused=B[b].text_sha1.map(ch[b])) for b in ("raid_slice", "detectrl")}
        assert all(v.fused.notna().all() for v in V.values())
        m = measures(V, th)
        R[n] = {"thresholds": {str(k): v for k, v in th.items()}, "threshold_plain@1": plain,
                "own_cal_polished@1": float((cp >= th[0.01]).mean()),
                "raid": {k: v for k, v in m["raid_slice"].items() if k[0] != "_"}}
    ix = S["A"].index
    meta = pd.Series(ix).str.split("|", expand=True).set_axis(["kind", "id", "llm"], axis=1)
    pol, raw = (meta.kind == HUMAN).values, (meta.kind == "direct_prompt").values
    flags = {}
    for n, s in S.items():
        s = s.reindex(ix).values
        assert not np.isnan(s).any()
        f = flags[n] = s >= T[n][0.01]
        k1 = pd.Series(f).groupby(meta.kind.values).mean()
        # equal terms: every model set to flag the share of polished humans the live model flags
        eq = s >= threshold_at_fpr(s[pol], flags["A"][pol].mean() + 1e-9)
        R[n] |= {"polished@1": float(f[pol].mean()), "polished@5": float((s[pol] >= T[n][0.05]).mean()),
                 "polished_plain@1": float((s[pol] >= R[n]["threshold_plain@1"]).mean()),
                 "edited_ai@1": float(k1[EDITED].mean()),
                 "edited_ai_equal_polished": float(
                     pd.Series(eq).groupby(meta.kind.values).mean()[EDITED].mean()),
                 "kinds@1": k1.to_dict(),
                 "polished@1_by_llm": pd.Series(f[pol]).groupby(meta.llm.values[pol]).mean().to_dict(),
                 "kinds@1_by_llm": {f"{k}|{g}": v for (k, g), v in pd.Series(f).groupby(
                     [meta.kind.values, meta.llm.values]).mean().items()}}
    # 95 % intervals, resampling papers
    rng, ids = np.random.default_rng(SEED), meta.id.unique()
    code = pd.Categorical(meta.id, categories=ids).codes
    bs = {n: [] for n in S}
    for _ in range(1000):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[code]
        km = [(meta.kind == k).values for k in EDITED]
        for n, f in flags.items():
            bs[n].append((np.average(f[pol], weights=w[pol]),
                          np.mean([np.average(f[m], weights=w[m]) for m in km]),
                          np.average(f[raw], weights=w[raw])))
    bs = {n: np.array(v) for n, v in bs.items()}
    for n in S:
        R[n]["polished@1_ci"] = np.quantile(bs[n][:, 0], [.025, .975]).tolist()
        R[n]["edited_gain_ci"] = np.quantile(bs[n][:, 1] - bs["A"][:, 1], [.025, .975]).tolist()
        R[n]["unedited_change_ci"] = np.quantile(bs[n][:, 2] - bs["A"][:, 2], [.025, .975]).tolist()
    return R, meta


def report(names: list[str], out: str) -> None:
    R, meta = measure(names)
    pol = (meta.kind == "paraphrase_polish_human").values
    for n in R:
        R[n]["pass"] = n != "A" and passes(R[n], R["A"])
    best = pick(R)
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    ci = lambda q: f"{100 * q[0]:.1f} to {100 * q[1]:.1f}"  # noqa: E731
    row = lambda lab, fn: f"| {lab} | " + " | ".join(fn(R[n]) for n in R) + " |"  # noqa: E731
    cnt = meta.kind.value_counts()
    L = ["# Step 2: benchmark-style training data, choosing part only", "",
         f"Rules: docs section 14.9. Passed: **{best or 'none'}**. A is the live model. % flagged "
         "as AI at each model's own 1 % point unless stated.", "",
         "| | " + " | ".join(R) + " |", "|" + "---|" * (len(R) + 1),
         row(f"**polished human** (n {pol.sum()}; must be ≤ 5.0)", lambda r: pc(r["polished@1"])),
         row("95 % interval", lambda r: ci(r["polished@1_ci"])),
         row("**edited AI, mean of six kinds** (must be ≥ live + 3)", lambda r: pc(r["edited_ai@1"])),
         row("gain over live, 95 % interval", lambda r: ci(r["edited_gain_ci"])),
         row("edited AI, every model set to the live model's polished-human rate",
             lambda r: pc(r["edited_ai_equal_polished"])),
         row("polished human, without the polish limit on the threshold",
             lambda r: pc(r["polished_plain@1"])),
         row("polished human, 5 % point", lambda r: pc(r["polished@5"])),
         row("our own polished calibration texts", lambda r: pc(r["own_cal_polished@1"]))]
    L += [row(f"{k} (n {cnt[k]})", lambda r, k=k: pc(r["kinds@1"][k])) for k in sorted(cnt.index)]
    L += [row(f"polished human by {g}", lambda r, g=g: pc(r["polished@1_by_llm"][g]))
          for g in sorted(R["A"]["polished@1_by_llm"])]
    L += [row("RAID abstracts (choose half), AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
          row("RAID AI caught", lambda r: pc(r["raid"]["tpr1"])),
          row("RAID human, 1 % point", lambda r: pc(r["raid"]["fpr1"])),
          row("RAID human, 5 % point", lambda r: pc(r["raid"]["fpr5"])),
          row("passes", lambda r: "yes" if r["pass"] else "no"), ""]
    print("\n".join(L))
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L))
    with open(f"{out}.json", "w") as f:
        json.dump({"passed": best, "n": cnt.to_dict(), "models": R}, f, indent=1, default=float)


# ------------------------------------------------------------------------------ blend check
# docs section 14.11, fixed before any blend was scored: every rule of section 14.4 that the
# choosing part can show, with the choosing margin of 5.0 % on polished humans
BLENDS = {"PA25": 0.25, "PA50": 0.50, "PA65": 0.65, "PA80": 0.80}   # share of P14, the rest A
BLEND_MAX_USD = 0.50


def blend_checks(r: dict, live: dict) -> dict[str, bool]:
    e = 1e-9
    k, lk = r["kinds@1"], live["kinds@1"]
    return {
        "polished human at the 1 % point ≤ 5.0 %": r["polished@1"] <= PASS_POLISHED + e,
        "edited AI ≥ live + 5 points, 95 % interval above 0":
            r["edited_ai@1"] - live["edited_ai@1"] >= 0.05 - e and r["edited_gain_ci"][0] > 0,
        "unedited AI ≥ live − 3 points": k["direct_prompt"] >= lk["direct_prompt"] - 0.03 - e,
        "RAID AUROC ≥ live − 0.005": r["raid"]["auroc"] >= live["raid"]["auroc"] - 0.005 - e,
        "RAID AI caught ≥ live − 3 points": r["raid"]["tpr1"] >= live["raid"]["tpr1"] - 0.03 - e,
        "RAID human, 1 % point ≤ 1 % or live's rate":
            r["raid"]["fpr1"] <= max(0.01, live["raid"]["fpr1"]) + e,
        "RAID human, 5 % point ≤ 5 % or live's rate":
            r["raid"]["fpr5"] <= max(0.05, live["raid"]["fpr5"]) + e,
    }


def blend_pick(R: dict, blends: list[str]) -> str | None:
    ok = [b for b in blends if all(R[b]["checks"].values())]
    return max(ok, key=lambda b: R[b]["edited_ai@1"]) if ok else None


def blend_report(names: list[str], out: str) -> None:
    blends = [n for n in names if n in BLENDS]
    R, meta = measure(names)
    for n in R:
        R[n]["checks"] = blend_checks(R[n], R["A"])
    best = blend_pick(R, blends)
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    ci = lambda q: f"{100 * q[0]:+.1f} to {100 * q[1]:+.1f}"  # noqa: E731
    head = lambda n: f"{n} ({round(100 * BLENDS[n])} % P14)" if n in BLENDS else n  # noqa: E731
    row = lambda lab, fn: f"| {lab} | " + " | ".join(fn(R[n]) for n in R) + " |"  # noqa: E731
    yn = lambda b: "yes" if b else "**no**"  # noqa: E731
    pol = (meta.kind == "paraphrase_polish_human").values
    L = ["# Step 3, first part: blends of P14 with the live model, choosing part only", "",
         f"Rules: docs section 14.11. Passed: **{best or 'none'}**. A is the live model "
         "(2026.12.4). % flagged as AI at each model's own 1 % point unless stated. "
         "The final-test texts are not scored.", "",
         "| | " + " | ".join(head(n) for n in R) + " |", "|" + "---|" * (len(R) + 1),
         row(f"**polished human** (n {pol.sum()})", lambda r: pc(r["polished@1"])),
         row("95 % interval", lambda r: f"{pc(r['polished@1_ci'][0])} to {pc(r['polished@1_ci'][1])}"),
         row("**edited AI, mean of six kinds**", lambda r: pc(r["edited_ai@1"])),
         row("change against live, 95 % interval", lambda r: ci(r["edited_gain_ci"])),
         row("**unedited AI**", lambda r: pc(r["kinds@1"]["direct_prompt"])),
         row("change against live, 95 % interval", lambda r: ci(r["unedited_change_ci"])),
         row("polished AI", lambda r: pc(r["kinds@1"]["paraphrase_polish_llm"])),
         row("back-translated AI", lambda r: pc(r["kinds@1"]["paraphrase_back_translation_llm"])),
         row("AI from example abstracts", lambda r: pc(r["kinds@1"]["prompt_few_shot"])),
         row("SICO-prompted AI", lambda r: pc(r["kinds@1"]["prompt_SICO"])),
         row("DIPPER-paraphrased AI", lambda r: pc(r["kinds@1"]["paraphrase_dipper_llm"])),
         row("RAID abstracts (choose half), AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
         row("RAID AI caught", lambda r: pc(r["raid"]["tpr1"])),
         row("RAID human, 1 % point", lambda r: pc(r["raid"]["fpr1"])),
         row("RAID human, 5 % point", lambda r: pc(r["raid"]["fpr5"]))]
    L += [row(c, lambda r, c=c: yn(r["checks"][c])) for c in R["A"]["checks"]]
    L += [row("**passes every check**", lambda r: "yes" if all(r["checks"].values()) else "no"), ""]
    for kind, lab in [("direct_prompt", "Unedited AI"), ("paraphrase_polish_llm", "Polished AI"),
                      ("paraphrase_back_translation_llm", "Back-translated AI")]:
        gens = sorted({g for g in meta.llm[meta.kind == kind]})
        L += [f"## {lab}, by generator", "", "| generator (n) | " + " | ".join(R) + " |",
              "|" + "---|" * (len(R) + 1)]
        for g in gens:
            n = int(((meta.kind == kind) & (meta.llm == g)).sum())
            L.append(row(f"{g} ({n})", lambda r, g=g: pc(r["kinds@1_by_llm"][f"{kind}|{g}"])))
        L.append("")
    print("\n".join(L))
    with open(f"{out}.md", "w") as f:
        f.write("\n".join(L))
    with open(f"{out}.json", "w") as f:
        json.dump({"passed": best, "blends": {b: BLENDS[b] for b in blends}, "models": R}, f,
                  indent=1, default=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["candidates", "plan", "run", "derive", "build", "report",
                                    "blend-report"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--limit", type=int, help="pilot: first N papers of each split")
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pay", action="store_true")
    ap.add_argument("--out", default="reports/step2_choose")
    a = ap.parse_args()
    if a.step == "run":
        if not a.pay:
            sys.exit("Generation is paid: pass --pay.")
        if a.cap > APPROVED - 5000:
            sys.exit("Keep the stop at least 5,000 points below the approved 150,000.")
        run(a.limit, a.cap, a.workers)
    elif a.step == "report":
        report(a.names, a.out)
    elif a.step == "blend-report":
        blend_report(a.names, a.out)
    else:
        {"candidates": candidates, "plan": plan, "derive": derive, "build": build}[a.step]()


if __name__ == "__main__":
    main()
