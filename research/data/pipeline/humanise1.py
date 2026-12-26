"""Humanised AI text, stage 1: training data, two training runs and the choosing rule
(docs sections 17.12-17.13, 17.20 and 17.21).

    python -m pipeline.humanise1 pool                 # free: 11,000 dated train-split papers to mine
    S2_CHECK_MIN=12 modal run -m pipeline.step2_modal --mode check --out humanise1/pool --max-usd 0.15
    python -m pipeline.humanise1 pool-windows         # free: version 2 windows -> humanise1/pool_fix.parquet
    (Modal: prepare-fix and score V2 on the pool, docs 17.21)
    python -m pipeline.humanise1 mine                 # free: mined humans from V2's pool scores
    python -m pipeline.humanise1 probe --pay          # PAID (Poe): 5 calls per unseen-humaniser candidate
    python -m pipeline.humanise1 plan                 # free: every paid call -> tasks.parquet
    python -m pipeline.humanise1 run --pay            # PAID (Poe), resumable, stops itself at CAP
    python -m pipeline.humanise1 build                # free: fc4h training set, choosing windows
    (Modal: train H14 and H15; score; docs 17.21)
    python -m pipeline.humanise1 report               # free: the seven checks, both seeds

Sent to Poe: titles and abstracts of open-access peS2o papers dated up to 2021, the AI abstracts
made from them, and our own prompts; nothing else. The user's own paper and the text of any skill
of theirs are never used.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import humanise as H
from . import step2
from .paths import DATASETS
from .textnorm import normalise, repair_glue, windows

OUT = DATASETS / "humanise1"
POOL = OUT / "pool"
SEED = 81
APPROVED, CAP, CHECK_EVERY = 135_000, 128_250, 24     # self-stop 5 % under the approved cap

# ------------------------------------------------------------------------------ fixed in docs 17.21
# Completing the humanised choosing set: stage 0's other 72 papers, the same writers and prompts.
# Half the papers are humanised by the stage 0 humanisers (seen in training), half by one cheap
# model that is never in training.
CHOOSE_WRITERS = ["gpt-5.4", "claude-sonnet-5.6", "qwen4-max"]
SEEN_HUMANISERS = ["claude-sonnet-5.6", "gpt-5.4"]
UNSEEN_CANDIDATES = ["gemini-3.5-flash-lite", "glm-5.3-flash", "gpt-5.4-nano"]
PROBE_MAX_PER_CALL, PROBE_MIN_OK = 60.0, 4            # pass: >= 4 of 5 calls, <= 60 points a call
# Training data (docs 17.20)
N_NEW, N_PAIRS = 200, 500
NEW_WRITERS = [("gpt-5.4", 70), ("qwen4-max", 70), ("mistral-5-flash", 60)]
TRAIN_HUMANISERS = [("claude-haiku-5.5", 200), ("gpt-5.4-mini", 125), ("qwen4-max", 50),
                    ("mistral-5-flash", 50), ("claude-sonnet-5.6", 25), ("gpt-5.4", 25),
                    ("llama-3.3-70b", 25)]
N_POOL, N_FRESH, N_MINE, POOL_ARXIV = 11_000, 1_000, 300, 0.60
MINE_FPR = 0.05                                        # mined: humans at or above V2's 5 % point
# Candidates and rule (docs 17.13 and 17.21)
SEEDS = (14, 15)
RECIPE = {"data": "fc4h", "num_labels": 4, "lr": 5e-5, "select_every": 0.25,
          "select_human_weight": 3.0}
CANDIDATES = {"R-last": "", "R-sel": "/sel"}
HUM_GAIN, HUM_HUMAN_MAX = 0.10, 0.05


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _quota(spec: list[tuple[str, int]]) -> list[str]:
    """Models with exact counts, spread evenly through the list (each model's i-th use sits at
    (i + 0.5) / count of the way)."""
    slots = [((i + 0.5) / k, j, m) for j, (m, k) in enumerate(spec) for i in range(k)]
    return [m for _, _, m in sorted(slots)]


# ------------------------------------------------------------------------------ mining pool
def pool() -> None:
    used = set()
    for d in ("step2", "fourclass", "humanise"):
        used |= set(pd.read_parquet(DATASETS / d / "candidates.parquet").id.astype(str))
    step2.candidates(out=POOL, seed=SEED, exclude=frozenset(used), splits={"train": N_POOL},
                     arxiv_share=POOL_ARXIV, fill=True)


def pool_papers() -> pd.DataFrame:
    c = pd.read_parquet(POOL / "candidates.parquet")
    c = c[~c.id.isin(set(pd.read_parquet(POOL / "overlap.parquet").id))].head(N_POOL)
    c = c.reset_index(drop=True)
    c["pos"] = c.index
    c["role"] = np.where(c.pos < len(c) - N_FRESH, "mine", "fresh")   # fresh: never trained on
    return c


def pool_windows() -> None:
    c = pool_papers()
    c.to_parquet(POOL / "papers.parquet", index=False)
    rows = [(f"pool|{r.id}|{w.index}", "pool", w.text) for r in c.itertuples()
            for w in windows(repair_glue(normalise(r.abstract)), already_normalised=True)]
    w = pd.DataFrame(rows, columns=["key", "part", "text"])
    w.to_parquet(OUT / "pool_fix.parquet", index=False)
    print(f"[humanise1] pool {c.role.value_counts().to_dict()} -> {len(w)} windows; fields "
          f"{c.field.value_counts().head(6).to_dict()}")


def v2_rule(name: str) -> tuple:
    """A version 2 model's fused map and thresholds, with the polished-calibration limit."""
    from .robust import SCORES, cal_table, calibrate
    from .train import threshold_at_fpr

    c = calibrate(cal_table(), pd.read_parquet(SCORES / name / "cal.parquet").set_index("key").logit)
    th = dict(c["thresholds"])
    cp = c["fused"](pd.read_parquet(SCORES / name / "calp.parquet").logit.values)
    th[0.01] = max(th[0.01], threshold_at_fpr(cp, step2.POLISHED_CAL_MAX))
    th[0.05] = min(th[0.05], th[0.01])
    return c["fused"], th


def text_means(fused, x: pd.DataFrame) -> pd.Series:
    return pd.Series(fused(x.logit.values)).groupby(x.key.str.rsplit("|", n=1).str[0].values).mean()


def mine() -> None:
    from .robust import SCORES

    fused, th = v2_rule("V2")
    s = text_means(fused, pd.read_parquet(SCORES / "V2" / "pool.parquet"))
    s.index = s.index.str.split("|").str[1]
    c = pd.read_parquet(POOL / "papers.parquet").set_index("id")
    c["v2"] = s.reindex(c.index)
    assert c.v2.notna().all()
    m = c[(c.role == "mine") & (c.v2 >= th[MINE_FPR])].sort_values("v2", ascending=False)
    m = m.head(N_MINE).reset_index()
    m.to_parquet(OUT / "mined.parquet", index=False)
    pm, fr = c[c.role == "mine"], c[c.role == "fresh"]
    info = {"pool": len(pm), "at_or_above_5pct": int((pm.v2 >= th[MINE_FPR]).sum()),
            "at_or_above_1pct": int((pm.v2 >= th[0.01]).sum()), "mined": len(m),
            "fresh@1": float((fr.v2 >= th[0.01]).mean()), "fresh@5": float((fr.v2 >= th[0.05]).mean()),
            "fields": m.field.value_counts().to_dict()}
    (OUT / "mined.json").write_text(json.dumps(info, indent=1))
    print(f"[humanise1] {info}")


# ------------------------------------------------------------------------------ probe (paid)
def _ledger(now: int) -> int:
    f = OUT / "ledger.json"
    if not f.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"start_balance": now, "cap": CAP, "approved": APPROVED,
                                 "started": _stamp()}))
    return json.loads(f.read_text())["start_balance"]


def probe() -> None:
    """5 humanise calls per unseen-humaniser candidate on stage 0's probe papers (texts thrown
    away). The cheapest that passes is the unseen humaniser (docs 17.21)."""
    base, key, bal, call = H._client()
    now = bal()
    start = _ledger(now)
    p = pd.read_parquet(H.OUT / "papers.parquet")
    p = p[p.role == "probe"].reset_index(drop=True)
    res = {}
    for j, model in enumerate(UNSEEN_CANDIDATES):
        before, ok, err = now, 0, []
        for i in range(5):
            r = p.iloc[(5 * j + i) % len(p)]
            msg, _, temp = H.message("hum_human", r.id, r.title, r.abstract, r.abstract, "H5", r.field)
            try:
                H._ask(call, base, key, model, msg, temp)
                ok += 1
            except Exception as e:  # noqa: BLE001
                err.append(str(e)[:120])
        now = bal()
        per = (before - now) / max(ok, 1)
        res[model] = {"points": before - now, "ok": ok, "per_call": round(per, 1), "errors": err,
                      "passes": ok >= PROBE_MIN_OK and per <= PROBE_MAX_PER_CALL}
        print(f"[humanise1] probe {model}: {ok}/5 ok, {before - now} points, {per:.1f} per call",
              flush=True)
    ok = [m for m in UNSEEN_CANDIDATES if res[m]["passes"]]
    pick = min(ok, key=lambda m: (res[m]["per_call"], UNSEEN_CANDIDATES.index(m))) if ok else None
    (OUT / "probe.json").write_text(json.dumps({"results": res, "unseen": pick}, indent=1))
    print(f"[humanise1] probe done; spent {start - now}; unseen humaniser: {pick}")


def unseen_humaniser() -> str | None:
    return json.loads((OUT / "probe.json").read_text())["unseen"]


# ------------------------------------------------------------------------------ plan
def train_papers() -> pd.DataFrame:
    """Step 2's and the four-class round's train papers that kept both their human and AI
    abstracts, in a fixed shuffled order."""
    out = []
    for d in ("step2", "fourclass"):
        p = pd.read_parquet(DATASETS / d / "papers.parquet")
        t = pd.read_parquet(DATASETS / d / "texts.parquet")
        g = t[(t.split == "train") & (t.kind == "gen")].set_index("id")
        p = p[(p.split == "train") & p.id.isin(g.index)].copy()
        p["gen_text"], p["gen_model"], p["source"] = g.text.reindex(p.id).values, \
            g.model.reindex(p.id).values, d
        out.append(p)
    p = pd.concat(out, ignore_index=True)
    p["h"] = [step2._h(SEED, i, "pairs") for i in p.id]
    return p.sort_values("h").reset_index(drop=True).drop(columns="h")


def plan() -> pd.DataFrame:
    unseen = unseen_humaniser()
    t = []
    # 1. the choosing set's other 72 papers (test split, recorded in stage 0)
    c = pd.read_parquet(H.OUT / "papers.parquet")
    c = c[(c.role == "stage0") & (c.pos >= H.N_RUN)]
    hums = SEEN_HUMANISERS + [unseen or SEEN_HUMANISERS[0], unseen or SEEN_HUMANISERS[1]]
    for r in c.itertuples():
        w, h = CHOOSE_WRITERS[r.pos % 3], hums[(r.pos + r.pos // 4) % 4]
        pr = H.HELD_OUT_PROMPTS[r.pos // 8 % 2]
        t += [("choose", r.id, r.pos, k, m, p_, r.field, r.title, r.abstract, "")
              for k, m, p_ in (("gen", w, ""), ("hum_ai", h, pr), ("hum_human", h, pr))]
    # 2-3. new AI abstracts on 200 train papers; humanised pairs on 500 (the 200 use the new one)
    p = train_papers().head(N_PAIRS)
    writers, hum = _quota(NEW_WRITERS), _quota(TRAIN_HUMANISERS)
    for i, r in enumerate(p.itertuples()):
        pr = H.TRAIN_PROMPTS[step2._h(SEED, r.id, "prompt") % 4]
        if i < N_NEW:
            t.append(("new", r.id, i, "gen", writers[i], "", r.field, r.title, r.abstract, ""))
        src = "" if i < N_NEW else r.gen_text
        t += [("pairs", r.id, i, "hum_ai", hum[i], pr, r.field, r.title, r.abstract, src),
              ("pairs", r.id, i, "hum_human", hum[i], pr, r.field, r.title, r.abstract, "")]
    # 4. mirrors of the mined humans: an AI abstract from the title, its polish, a polish of the
    # human text (step 2's six models and prompts, the polisher offset as in step 2)
    m = pd.read_parquet(OUT / "mined.parquet")
    k = step2.MODELS
    for i, r in enumerate(m.itertuples()):
        gen, pol = k[i % len(k)], k[(i + i // len(k)) % len(k)]
        t += [("mine", r.id, i, "gen", gen, "", r.field, r.title, r.abstract, ""),
              ("mine", r.id, i, "polish_ai", pol, "", r.field, r.title, r.abstract, ""),
              ("mine", r.id, i, "polish_human", pol, "", r.field, r.title, r.abstract, "")]
    t = pd.DataFrame(t, columns=["job", "id", "pos", "kind", "model", "prompt", "field", "title",
                                 "abstract", "src"])
    t["task_id"] = t.job + "|" + t.id + "|" + t.kind
    assert t.task_id.is_unique
    t.to_parquet(OUT / "tasks.parquet", index=False)
    print(t.groupby(["job", "kind", "model"]).size().to_string())
    est = expected(t)
    print(f"[humanise1] {len(t)} calls; expected {est:,.0f} points (cap {APPROVED:,}, self-stop {CAP:,})")
    return t


# points per call measured in stage 0 and earlier rounds (docs 17.19, 17.7); unseen from the probe
PRICE = {("gpt-5.4", "gen"): 119, ("gpt-5.4", "hum"): 131, ("claude-sonnet-5.6", "gen"): 390,
         ("claude-sonnet-5.6", "hum"): 249, ("qwen4-max", "gen"): 161, ("qwen4-max", "hum"): 161,
         ("mistral-5-flash", "gen"): 18, ("mistral-5-flash", "hum"): 18,
         ("claude-haiku-5.5", "hum"): 21.4, ("claude-haiku-5.5", "gen"): 134.2,
         ("gpt-5.4-mini", "hum"): 38.5, ("gpt-5.4-mini", "gen"): 35.5,
         ("llama-3.3-70b", "hum"): 14.4, ("llama-3.3-70b", "gen"): 8.0,
         ("llama-4-maverick", "hum"): 10.0, ("llama-4-maverick", "gen"): 8.3,
         ("gemma-4-26b-a4b", "hum"): 8.1, ("gemma-4-26b-a4b", "gen"): 7.3,
         ("gpt-4o-mini", "hum"): 6.5, ("gpt-4o-mini", "gen"): 5.3}


def expected(t: pd.DataFrame) -> float:
    f = OUT / "probe.json"
    pr = json.loads(f.read_text())["results"] if f.exists() else {}
    def one(m, k):  # noqa: E306
        k = "gen" if k == "gen" else "hum"
        return PRICE.get((m, k)) or pr.get(m, {}).get("per_call") or 60.0
    return float(sum(one(m, k) for m, k in zip(t.model, t.kind)))


# ------------------------------------------------------------------------------ run (paid)
def _log() -> pd.DataFrame:
    f = OUT / "generations.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return pd.DataFrame(rows, columns=["task_id", "job", "kind", "id", "model", "prompt",
                                       "temperature", "text", "usage", "generated_at"]
                        ).drop_duplicates("task_id", keep="last")


def message(r, src: str) -> tuple[str, str, float]:
    if r.kind in ("polish_ai", "polish_human"):
        msg, i, temp = step2.message("polish", r.id, r.title, r.abstract, src)
        return msg, str(i), temp
    if r.kind == "gen":
        msg, i, temp = step2.message("gen", r.id, r.title, r.abstract, src)
        return msg, str(i), temp
    return H.message(r.kind, r.id, r.title, r.abstract, src, r.prompt, r.field)


def source(r, g: pd.Series) -> str | None:
    """What the call edits: the human abstract, or the paper's AI abstract of this job."""
    if r.kind == "gen" or r.kind in ("hum_human", "polish_human"):
        return r.abstract
    if r.src:
        return step2.clean(r.src)
    j = "new" if r.job == "pairs" else r.job
    x = g.get(f"{j}|{r.id}|gen")
    return step2.clean(x) if x else None


def run(workers: int) -> None:
    base, key, bal, call = H._client()
    now = bal()
    start = _ledger(now)
    stop, lock, errs = threading.Event(), threading.Lock(), []

    def one(r, src: str) -> None:
        if stop.is_set():
            return
        msg, i, temp = message(r, src)
        try:
            text, usage, _ = H._ask(call, base, key, r.model, msg, temp)
        except Exception as e:  # noqa: BLE001 - one failed text must not lose the rest
            with lock:
                errs.append(f"{r.job}/{r.kind}/{r.model}: {str(e)[:120]}")
                if len(errs) >= 80:
                    stop.set()
            return
        row = {"task_id": r.task_id, "job": r.job, "kind": r.kind, "id": r.id, "model": r.model,
               "prompt": i, "temperature": temp, "text": text, "usage": usage,
               "generated_at": _stamp()}
        with lock, (OUT / "generations.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    t = pd.read_parquet(OUT / "tasks.parquet")
    print(f"[humanise1] {len(t)} calls planned; spent so far {start - now}; stops at {CAP}",
          flush=True)
    meter = OUT / "meter.jsonl"
    # docs 17.20: choosing set first, then new abstracts, humanised pairs, mining last; within a
    # job the AI abstracts come before the edits that start from them
    steps = [("choose", ["gen"]), ("choose", ["hum_ai", "hum_human"]), ("new", ["gen"]),
             ("pairs", ["hum_ai", "hum_human"]), ("mine", ["gen"]),
             ("mine", ["polish_ai", "polish_human"])]
    for job, kinds in steps:
        g = _log().set_index("task_id").text
        todo = []
        for r in t[(t.job == job) & t.kind.isin(kinds) & ~t.task_id.isin(g.index)].sort_values(
                ["model", "pos"]).itertuples():
            src = source(r, g)
            if src:
                todo.append((r, src))
        chunks = [list(x) for _, x in pd.Series(todo, dtype=object).groupby(
            [r.model for r, _ in todo], sort=False)] if todo else []
        chunks = [c[i:i + CHECK_EVERY] for c in chunks for i in range(0, len(c), CHECK_EVERY)]
        for n, ch in enumerate(chunks):
            if start - now >= CAP or stop.is_set():
                print(f"[humanise1] STOP: spent {start - now}, errors {errs[-3:]}", flush=True)
                return
            before, done0 = now, len(_log())
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda a: one(*a), ch))
            now = bal()
            with meter.open("a") as f:
                f.write(json.dumps({"job": job, "model": ch[0][0].model, "kinds": kinds[0],
                                    "calls": len(ch), "ok": len(_log()) - done0,
                                    "points": before - now}) + "\n")
            print(f"[humanise1] {job}/{kinds[0]} chunk {n + 1}/{len(chunks)} {ch[0][0].model}: "
                  f"{before - now} points; spent {start - now}; errors {len(errs)}", flush=True)
    print(f"[humanise1] RUN FINISHED spent {start - now}; balance {now}; errors {len(errs)} "
          f"{errs[:4]}", flush=True)


def meter() -> pd.DataFrame:
    m = pd.read_json(OUT / "meter.jsonl", lines=True)
    s = m.groupby(["job", "model", "kinds"])[["calls", "ok", "points"]].sum()
    s["per_call"] = (s.points / s.ok.clip(lower=1)).round(1)
    print(s.to_string(), f"\ntotal {int(m.points.sum())} points, {int(m.calls.sum())} calls")
    return s


# ------------------------------------------------------------------------------ texts and build
BAD = r"(?i)\b(?:as an ai|i cannot|i can't|please provide|\[your|\[insert)\b"
CLS = {"original": 0, "hum_human": 1, "polish_human": 1, "gen": 2, "hum_ai": 3, "polish_ai": 3}


def train_texts() -> pd.DataFrame:
    """New training texts: job, id, kind, cls, text, sim, model. Training keeps an edit only at
    similarity >= 0.4 and only with its twin, on both sides (docs 17.11)."""
    from .academic2 import similarity

    t = pd.read_parquet(OUT / "tasks.parquet")
    g = _log()
    gs = g.set_index("task_id").text          # raw: source() cleans what it returns
    g = g[g.job != "choose"].merge(t[["task_id", "pos", "title", "abstract", "src", "field"]],
                                   on="task_id")
    g["text"] = g.text.map(step2.clean)
    rows = []
    for r in g.itertuples():
        src = None if r.kind == "gen" else source(r, gs)
        sim = similarity(r.text, src) if src else np.nan
        rows.append((r.job, r.id, r.kind, CLS[r.kind], r.text, sim, r.model))
    m = pd.read_parquet(OUT / "mined.parquet")
    mine_ok = set(g.id[(g.job == "mine")])
    rows += [("mine", r.id, "original", 0, r.abstract, np.nan, "") for r in m.itertuples()
             if r.id in mine_ok]
    d = pd.DataFrame(rows, columns=["job", "id", "kind", "cls", "text", "sim", "model"])
    n, odd = d.text.str.split().str.len(), d.text.str.contains(BAD, regex=True)
    edit = d.kind.isin(["hum_ai", "hum_human", "polish_ai", "polish_human"])
    low = edit & (d.sim < step2.MIN_SIM)
    ok = (n >= 40) & ~odd & ~low
    print(f"[humanise1] training texts kept {ok.sum()}/{len(d)}; short {(n < 40).sum()}, chat "
          f"{odd.sum()}, edits below {step2.MIN_SIM}: {d[low].kind.value_counts().to_dict()}")
    d = d[ok]
    e = d.kind.isin(["hum_ai", "hum_human", "polish_ai", "polish_human"])
    twin = d[e].groupby(["job", "id"]).kind.transform("nunique").reindex(d.index)
    alone = e & (twin < 2)
    print(f"[humanise1] edits without their twin, dropped: {int(alone.sum())}")
    return d[~alone].reset_index(drop=True)


def choose_texts() -> pd.DataFrame:
    """The humanised choosing set: stage 0's 48 papers and the 72 made here, under stage 0's
    evaluation filter (every humanised AI text; humanised human at similarity >= 0.4)."""
    from .academic2 import similarity

    s0 = pd.read_parquet(H.OUT / "texts.parquet").assign(stage=0)
    p = pd.read_parquet(H.OUT / "papers.parquet").set_index("id")
    g = _log()
    g = g[g.job == "choose"].copy()
    g["text"] = g.text.map(step2.clean)
    gen = g[g.kind == "gen"].set_index("id")
    ids = sorted(set(g.id))
    rows = [(i, "original", p.abstract[i], np.nan, "", "", "") for i in ids]
    for r in g.itertuples():
        src = p.abstract[r.id] if r.kind == "hum_human" else gen.text.get(r.id)
        sim = similarity(r.text, src) if r.kind != "gen" and src else np.nan
        rows.append((r.id, r.kind, r.text, sim, r.model, str(r.prompt) if r.kind != "gen" else "",
                     gen.model.get(r.id, "")))
    d = pd.DataFrame(rows, columns=["id", "kind", "text", "sim", "model", "prompt", "writer"])
    n, odd = d.text.str.split().str.len(), d.text.str.contains(BAD, regex=True)
    low = (d.kind == "hum_human") & (d.sim < step2.MIN_SIM)
    ok = (n >= 40) & ~odd & ~low
    print(f"[humanise1] choosing texts (new) kept {ok.sum()}/{len(d)}; humanised human below "
          f"{step2.MIN_SIM}: {int(low.sum())}")
    return pd.concat([s0, d[ok].assign(stage=1)], ignore_index=True)


def build() -> None:
    from .fourclass import v2_windows

    new = train_texts()
    new.to_parquet(OUT / "train_texts.parquet", index=False)
    print(new.groupby(["job", "kind"]).agg(n=("id", "size"), sim=("sim", "median")).to_string())
    w = v2_windows(new.assign(kind=new.job + "-" + new.kind), "hum1").assign(role="ft")
    base = pd.read_parquet(DATASETS / "fc4" / "ft_data.parquet")      # V2's training set
    o = pd.concat([base, w[base.columns]], ignore_index=True)
    assert o.win_id.is_unique and set(o.label) == {0, 1, 2, 3}
    (DATASETS / "fc4h").mkdir(exist_ok=True)
    o.to_parquet(DATASETS / "fc4h" / "ft_data.parquet", index=False)
    f = o[o.role == "ft"]
    print(f"[humanise1] fc4h: ft windows {len(f)} (V2 had {int((base.role == 'ft').sum())}) by class "
          f"{f.label.value_counts().sort_index().to_dict()}; added {len(w)} "
          f"{w.label.value_counts().sort_index().to_dict()}")
    # choosing windows: humanised set (v1 for the live model, v2 for the rest) and fresh humans
    c = choose_texts()
    c.to_parquet(OUT / "choose_texts.parquet", index=False)
    fresh = pd.read_parquet(POOL / "papers.parquet")
    fresh = fresh[fresh.role == "fresh"]
    rows = []
    for k, tx in [(f"{r.kind}|{r.id}", r.text) for r in c.itertuples()]:
        rows += [(f"{k}|{x.index}", "h1v1", x.text) for x in windows(normalise(tx), already_normalised=True)]
        rows += [(f"{k}|{x.index}", "h1v2", x.text)
                 for x in windows(repair_glue(normalise(tx)), already_normalised=True)]
    for r in fresh.itertuples():
        rows += [(f"fresh|{r.id}|{x.index}", "fv1", x.text)
                 for x in windows(normalise(r.abstract), already_normalised=True)]
        rows += [(f"fresh|{r.id}|{x.index}", "fv2", x.text)
                 for x in windows(repair_glue(normalise(r.abstract)), already_normalised=True)]
    x = pd.DataFrame(rows, columns=["key", "part", "text"])
    x.to_parquet(OUT / "choose_fix.parquet", index=False)
    print(f"[humanise1] choosing texts {c.groupby(['stage', 'kind']).size().to_dict()}; windows "
          f"{x.part.value_counts().to_dict()}")


# ------------------------------------------------------------------------------ rule and report
def names() -> list[str]:
    return [f"H{s}{'sel' if c == 'R-sel' else ''}" for s in SEEDS for c in CANDIDATES]


def cand_of(name: str) -> tuple[str, int]:
    return ("R-sel" if name.endswith("sel") else "R-last"), int(name[1:3])


def hum_flags(name: str) -> pd.DataFrame:
    """Per humanised-choosing text and fresh human: flag at the model's own 1 % and 5 % points.
    A and Av2 keep the live rule; the rest get the polished-calibration limit."""
    from .robust import SCORES, cal_table, calibrate

    src, live = {"A": ("A", True), "Av2": ("A", True)}.get(name, (name, False))
    if live:
        c = calibrate(cal_table(), pd.read_parquet(SCORES / src / "cal.parquet").set_index("key").logit)
        fused, th = c["fused"], dict(c["thresholds"])
    else:
        fused, th = v2_rule(src)
    v = "v1" if name == "A" else "v2"
    out = []
    for part in (f"h1{v}", f"f{v}"):
        s = text_means(fused, pd.read_parquet(SCORES / src / f"{part}.parquet"))
        out.append(pd.DataFrame({"key": s.index, "score": s.values, "flag1": s.values >= th[0.01],
                                 "flag5": s.values >= th[0.05]}))
    f = pd.concat(out, ignore_index=True)
    f[["kind", "id"]] = f.key.str.split("|", expand=True)
    return f


def hum_checks(f: pd.DataFrame, a: pd.DataFrame, b: int = 2000) -> dict:
    """Checks 6 and 7 (docs 17.13): humanised AI against live, paired by paper; humanised human."""
    x = f[f.kind == "hum_ai"].set_index("id").flag1.astype(float)
    y = a[a.kind == "hum_ai"].set_index("id").flag1.astype(float).reindex(x.index)
    assert y.notna().all()
    d = (x - y).values
    rng = np.random.default_rng(SEED)
    bs = [d[i].mean() for i in (rng.integers(0, len(d), len(d)) for _ in range(b))]
    lo, hi = np.quantile(bs, [.025, .975])
    hh = f[f.kind == "hum_human"].flag1
    fr = f[f.kind == "fresh"]
    return {"humanised_ai@1": float(x.mean()), "humanised_gain": float(d.mean()),
            "humanised_gain_ci": [float(lo), float(hi)], "n_hum_ai": int(len(x)),
            "humanised_human@1": float(hh.mean()), "n_hum_human": int(len(hh)),
            "humanised_human@5": float(f[f.kind == "hum_human"].flag5.mean()),
            "fresh@1": float(fr.flag1.mean()), "fresh@5": float(fr.flag5.mean()), "n_fresh": int(len(fr))}


def all_checks(r: dict, live: dict) -> dict[str, bool]:
    from .fourclass import checks

    e = 1e-9
    return checks(r, live) | {
        "humanised AI ≥ live + 10 points, 95 % interval above 0":
            r["humanised_gain"] >= HUM_GAIN - e and r["humanised_gain_ci"][0] > 0,
        "humanised human at the 1 % point ≤ 5.0 %": r["humanised_human@1"] <= HUM_HUMAN_MAX + e}


def eligible(R: dict) -> dict[str, bool]:
    """A candidate is eligible only if both seeds pass all seven checks (docs 17.13)."""
    return {c: all(all(R[n]["checks"].values()) for n in names() if cand_of(n)[0] == c)
            for c in CANDIDATES}


def winner(R: dict) -> str | None:
    ok = [c for c, v in eligible(R).items() if v]
    mean = lambda c: np.mean([R[n]["edited_ai@1"] for n in names() if cand_of(n)[0] == c])  # noqa: E731
    return max(ok, key=mean) if ok else None


def without(r: dict, meta: pd.DataFrame, kind: str, drop: str) -> float:
    m = meta[(meta.kind == kind) & (meta.llm != drop)].llm.value_counts()
    return float(sum(r["kinds@1_by_llm"][f"{kind}|{g}"] * n for g, n in m.items()) / m.sum())


def report(out: str) -> None:
    from .step2 import measure

    cands = names()
    R, meta = measure(cands + ["V2", "Av2"], live_rule=("A", "Av2"))
    hf = {n: hum_flags(n) for n in R}
    for n in R:
        R[n] |= hum_checks(hf[n], hf["A"])
        R[n]["checks"] = all_checks(R[n], R["A"])
        R[n]["polished_ai_without_claude_instant"] = without(
            R[n], meta, "paraphrase_polish_llm", "Claude-instant")
    el, best = eligible(R), winner(R)
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    ci = lambda q: f"{100 * q[0]:+.1f} to {100 * q[1]:+.1f}"  # noqa: E731
    row = lambda lab, fn: f"| {lab} | " + " | ".join(fn(R[n]) for n in R) + " |"  # noqa: E731
    yn = lambda b: "yes" if b else "**no**"  # noqa: E731
    pol = (meta.kind == "paraphrase_polish_human").values
    lk = R["A"]["kinds@1"]
    L = ["# Humanised AI text, stage 1: choosing part", "",
         "Rules: docs sections 17.6, 17.13 and 17.21, fixed before any scoring. Candidates R-last "
         "and R-sel, seeds 14 and 15 (H14 = R-last seed 14, H14sel = R-sel seed 14, ...). A is the "
         "live model (2026.12.4) as deployed; V2 is last round's run; Av2 is A on version 2 windows. "
         "% flagged as AI at each model's own 1 % point unless stated. No final-test text and no "
         "test set B was scored.", "",
         f"**Eligible (both seeds pass all seven checks):** "
         + ", ".join(f"{c} {'yes' if v else 'no'}" for c, v in el.items())
         + f". **Chosen: {best or 'none, 2026.12.4 stays'}.**", "",
         "| | " + " | ".join(R) + " |", "|" + "---|" * (len(R) + 1),
         row(f"**polished human** (n {pol.sum()})", lambda r: pc(r["polished@1"])),
         row("**edited AI, mean of six kinds**", lambda r: pc(r["edited_ai@1"])),
         row("change against live, 95 % interval", lambda r: ci(r["edited_gain_ci"])),
         row("**unedited AI**", lambda r: pc(r["kinds@1"]["direct_prompt"])),
         row("**polished AI**", lambda r: pc(r["kinds@1"]["paraphrase_polish_llm"])),
         row("RAID abstracts (choose half), AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
         row("RAID AI caught", lambda r: pc(r["raid"]["tpr1"])),
         row("RAID human, 1 % point", lambda r: pc(r["raid"]["fpr1"])),
         row("RAID human, 5 % point", lambda r: pc(r["raid"]["fpr5"])),
         row(f"**humanised AI** (n {R['A']['n_hum_ai']})", lambda r: pc(r["humanised_ai@1"])),
         row("change against live, 95 % interval", lambda r: ci(r["humanised_gain_ci"])),
         row(f"**humanised human** (n {R['A']['n_hum_human']})", lambda r: pc(r["humanised_human@1"]))]
    L += [row(c, lambda r, c=c: yn(r["checks"][c])) for c in R["A"]["checks"]]
    L += [row("**all seven checks**", lambda r: "yes" if all(r["checks"].values()) else "no"), "",
          "## Reported outside the rule", "",
          "| | " + " | ".join(R) + " |", "|" + "---|" * (len(R) + 1),
          row("polished AI, with Claude-instant (check 5 as fixed)",
              lambda r: pc(r["kinds@1"]["paraphrase_polish_llm"])),
          row("polished AI, without Claude-instant", lambda r: pc(r["polished_ai_without_claude_instant"])),
          row("check 5 without Claude-instant (≥ live − 3)", lambda r: yn(
              r["polished_ai_without_claude_instant"] >= R["A"]["polished_ai_without_claude_instant"] - 0.03 - 1e-9)),
          row("humanised human, 5 % point", lambda r: pc(r["humanised_human@5"])),
          row(f"fresh pool humans, 1 % point (n {R['A']['n_fresh']})", lambda r: pc(r["fresh@1"])),
          row("fresh pool humans, 5 % point", lambda r: pc(r["fresh@5"])),
          row("polished human, 5 % point", lambda r: pc(r["polished@5"])),
          row("our own polished calibration texts", lambda r: pc(r["own_cal_polished@1"]))]
    cnt = meta.kind.value_counts()
    from .fourclass import KINDS
    L += [row(f"{lab} (n {cnt[k]})", lambda r, k=k: pc(r["kinds@1"][k]))
          for k, lab in KINDS.items() if k in cnt]
    L.append("")
    # humanised AI by group
    ct = pd.read_parquet(OUT / "choose_texts.parquet")
    ha = ct[ct.kind == "hum_ai"].set_index("id")
    unseen = unseen_humaniser()
    groups = {"all": list(ha.index)}
    for k, col in (("writer", "writer"), ("humaniser", "model"), ("prompt", "prompt")):
        for v in sorted(ha[col].unique()):
            groups[f"{k} {v}"] = list(ha.index[ha[col] == v])
    groups["seen humanisers"] = list(ha.index[ha.model.isin(SEEN_HUMANISERS)])
    groups[f"unseen humaniser ({unseen})"] = list(ha.index[~ha.model.isin(SEEN_HUMANISERS)])
    for lo_, hi_, lab in ((0, .4, "< 0.4"), (.4, .6, "0.4-0.6"), (.6, .8, "0.6-0.8"), (.8, 1.01, "≥ 0.8")):
        groups[f"similarity {lab}"] = list(ha.index[(ha.sim >= lo_) & (ha.sim < hi_)])
    L += ["## Humanised AI caught, by group (1 % point)", "", "| group | n | " + " | ".join(R) + " |",
          "|" + "---|" * (len(R) + 2)]
    for k, ids in groups.items():
        if not ids:
            continue
        v = {n: hf[n][hf[n].kind == "hum_ai"].set_index("id").flag1.reindex(ids).mean() for n in R}
        L.append(f"| {k} | {len(ids)} | " + " | ".join(pc(v[n]) for n in R) + " |")
    hh = ct[ct.kind == "hum_human"].set_index("id")
    L += ["", "## Humanised human flagged, by humaniser (1 % point)", "",
          "| humaniser | n | " + " | ".join(R) + " |", "|" + "---|" * (len(R) + 2)]
    for h in sorted(hh.model.unique()):
        ids = list(hh.index[hh.model == h])
        v = {n: hf[n][hf[n].kind == "hum_human"].set_index("id").flag1.reindex(ids).mean() for n in R}
        L.append(f"| {h} | {len(ids)} | " + " | ".join(pc(v[n]) for n in R) + " |")
    for kind, lab in KINDS.items():
        gens = sorted({g for g in meta.llm[meta.kind == kind]})
        L += ["", f"## {lab}, by generator", "", "| generator (n) | " + " | ".join(R) + " |",
              "|" + "---|" * (len(R) + 1)]
        for g in gens:
            n_ = int(((meta.kind == kind) & (meta.llm == g)).sum())
            L.append(row(f"{g} ({n_})", lambda r, g=g, kind=kind: pc(r["kinds@1_by_llm"][f"{kind}|{g}"])))
    L.append("")
    print("\n".join(L))
    with open(f"{out}.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(f"{out}.json", "w") as fh:
        json.dump({"eligible": el, "chosen": best, "recipe": RECIPE, "seeds": SEEDS,
                   "live_kinds@1": lk, "models": R}, fh, indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "pool-windows", "mine", "probe", "plan", "run",
                                    "meter", "build", "report"])
    ap.add_argument("--out", default="reports/humanise_stage1")
    ap.add_argument("--pay", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd in ("probe", "run") and not a.pay:
        sys.exit("Paid: add --pay.")
    if a.cmd == "probe":
        probe()
    elif a.cmd == "run":
        run(a.workers)
    elif a.cmd == "report":
        report(a.out)
    else:
        {"pool": pool, "pool-windows": pool_windows, "mine": mine, "plan": plan, "meter": meter,
         "build": build}[a.cmd]()
