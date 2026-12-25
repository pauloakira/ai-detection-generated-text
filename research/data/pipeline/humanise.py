"""Humanised AI text, stage 0: measure the gap (docs sections 17.9-17.14 and 17.17).

    python -m pipeline.humanise candidates            # free: dated test-split peS2o papers
    S2_CHECK_MIN=3 modal run -m pipeline.step2_modal --mode check --out humanise --max-usd 0.02
    python -m pipeline.humanise plan                  # free: papers and paid calls -> tasks.parquet
    python -m pipeline.humanise probe --pay           # PAID (Poe): 5 calls per unmeasured model
    python -m pipeline.humanise run --pay             # PAID (Poe), resumable, stops itself at CAP
    python -m pipeline.humanise windows               # free: v1 and v2 windows -> humanise/fix.parquet
    (Modal: prepare-fix and score A and V2, see docs 17.17)
    python -m pipeline.humanise report                # free: gap, go / stop, prices

Sent to Poe: titles and abstracts of open-access peS2o papers dated up to 2021, the AI abstracts
made from them, and the prompts below; nothing else. The user's own paper and the text of any
skill of theirs are never used.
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

from . import step2
from .paths import DATASETS
from .textnorm import normalise, repair_glue, windows

OUT = DATASETS / "humanise"
SEED = 71
N_STAGE0, N_PROBE = 120, 20
# After the probe (docs 17.18): only the first 48 stage 0 papers are generated, to stay inside the
# approved cap; the other 72 stay recorded (never used by test set B).
N_RUN = 48
APPROVED, CAP, CHECK_EVERY = 60_000, 57_000, 24      # self-stop 5 % under the approved cap

# Our own prompts (docs 17.11). H1-H4 train (stage 1 only); H5 and H6 are held out: evaluation only.
TAIL = " Output only the abstract.\n\n{src}"
HUMANISE = {
    "H1": "Rewrite this abstract so it reads as if a working researcher wrote it by hand. Vary "
          "sentence length, use plain verbs, and cut stock phrases and filler. Keep every claim, "
          "number and technical term.",
    "H2": "Edit this abstract to remove the signs of AI writing: generic openers, words like "
          "\"crucial\", \"delve\", \"novel\", \"leverage\" and \"comprehensive\", paired adjectives, "
          "tidy three-part lists and closing summary sentences. Change nothing else.",
    "H3": "You are a {field} researcher revising a co-author's draft abstract before submission. "
          "Make it sound like your own voice: direct, specific, a little uneven, no marketing tone. "
          "Keep the content and length.",
    "H4": "Make this abstract less polished and more natural. Allow one long sentence and one short "
          "one, prefer active voice, drop hedges that add nothing, and do not repeat the same "
          "sentence pattern. Keep the meaning.",
    "H5": "First, silently note which phrases in this abstract sound machine-written. Then rewrite "
          "it so none of them remain and it reads like a scientist's own summary of their work.",
    "H6": "Rewrite this abstract in the plain style of a careful human author: say what was done and "
          "found, in concrete words, with British spelling, no buzzwords and no summarising last "
          "line. Keep all facts.",
}
TRAIN_PROMPTS, HELD_OUT_PROMPTS = ("H1", "H2", "H3", "H4"), ("H5", "H6")

# docs 17.10 / 17.12
WRITERS = ["gpt-5.4", "claude-sonnet-5.6", "gemini-4-hydrogen", "qwen4-max"]
HUMANISERS = ["claude-sonnet-5.6", "gpt-5.4", "gemini-4-hydrogen", "glm-5.3"]
SEEN = {"claude-sonnet-5.6", "gpt-5.4"}               # stage 1 training humanisers
# points per call: measured (2026-12-23) or estimated from list prices (docs 17.14)
ESTIMATE = {"claude-sonnet-5.6": 222, "gemini-4-hydrogen": 86, "glm-5.3": 68, "qwen4-max": 59,
            "mistral-5-flash": 8, "deepseek-v4.1-flash-1017": 14, "grok-4.7": 78}
MEASURED = {"gpt-5.4": {"gen": 121.4, "humanise": 135.5}}
PROBE = {"claude-sonnet-5.6": ["gen"] * 3 + ["humanise"] * 2,
         "gemini-4-hydrogen": ["gen"] * 3 + ["humanise"] * 2,
         "qwen4-max": ["gen"] * 3 + ["humanise"] * 2,
         "mistral-5-flash": ["gen"] * 3 + ["humanise"] * 2,
         "glm-5.3": ["humanise"] * 5,
         "grok-4.7": ["gen"] * 5, "deepseek-v4.1-flash-1017": ["gen"] * 5}
DROP_FACTOR = 3                                       # a model billing > 3x its estimate is dropped
OPTS = {"reasoning_effort": "minimal"}                # tried first; left out if the model refuses it
GO_GAP, GO_LO = 0.15, 0.0                             # go / stop, fixed in docs 17.12


# ------------------------------------------------------------------------------ papers and plan
def candidates() -> None:
    used = set()
    for d in ("step2", "fourclass"):
        used |= set(pd.read_parquet(DATASETS / d / "candidates.parquet").id.astype(str))
    step2.candidates(out=OUT, seed=SEED, exclude=frozenset(used),
                     splits={"test": N_STAGE0 + N_PROBE})


def models_in_use() -> tuple[list[str], list[str]]:
    """Writers and humanisers after the probe: a dropped model's share goes to the others of its
    group (docs 17.17)."""
    f = OUT / "dropped.json"
    drop = set(json.loads(f.read_text())) if f.exists() else set()
    w = [m for m in WRITERS if m not in drop]
    seen = [m for m in HUMANISERS if m in SEEN and m not in drop]
    unseen = [m for m in HUMANISERS if m not in SEEN and m not in drop]
    seen, unseen = seen or unseen, unseen or seen
    return w, [seen[0], seen[-1], unseen[0], unseen[-1]]


def plan() -> pd.DataFrame:
    c = pd.read_parquet(OUT / "candidates.parquet")
    c = c[c.split == "test"]
    c = c[~c.id.isin(set(pd.read_parquet(OUT / "overlap.parquet").id))].reset_index(drop=True)
    assert len(c) >= N_STAGE0 + N_PROBE, len(c)
    c["role"] = ["stage0"] * N_STAGE0 + ["probe"] * N_PROBE + ["spare"] * (len(c) - N_STAGE0 - N_PROBE)
    c["pos"] = c.groupby("role").cumcount()
    c.to_parquet(OUT / "papers.parquet", index=False)      # all recorded: B never draws them
    w, h = models_in_use()
    t = []
    for r in c[(c.role == "stage0") & (c.pos < N_RUN)].itertuples():
        writer, hum = w[r.pos % len(w)], h[(r.pos + r.pos // 4) % 4]
        prompt = HELD_OUT_PROMPTS[r.pos // 8 % 2]
        t += [(r.id, "gen", writer, ""), (r.id, "hum_ai", hum, prompt),
              (r.id, "hum_human", hum, prompt)]
    t = pd.DataFrame(t, columns=["id", "kind", "model", "prompt"])
    t["task_id"] = t.id + "|" + t.kind
    t = t.merge(c[["id", "pos", "field", "title", "abstract"]], on="id")
    t.to_parquet(OUT / "tasks.parquet", index=False)
    print(t.groupby(["kind", "model", "prompt"]).size().to_string())
    return t


def message(kind: str, id_: str, title: str, abstract: str, src: str, prompt: str,
            field: str = "") -> tuple[str, int | str, float]:
    if kind == "gen":
        return step2.message("gen", id_, title, abstract, src)
    temp = [0.7, 1.0][step2._h(SEED, id_, "humanise") // 100 % 2]   # both sides share it
    text = HUMANISE[prompt].format(field=field.replace("_", " ") or "research") + TAIL
    return text.format(src=src), prompt, temp


# ------------------------------------------------------------------------------ paid calls
def _client():
    from .generate_api import balance, call, provider

    prov, base, key = provider()
    if prov != "poe":
        sys.exit("The cap is only enforceable on Poe.")
    return base, key, (lambda: balance(prov, key)), call


def _ask(call, base, key, model, msg, temp) -> tuple[str, dict, bool]:
    """One chat call; reasoning_effort minimal first, without it if the model rejects it."""
    for opts in (OPTS, {}):
        try:
            a = call(f"{base}/chat/completions", key, {
                "model": model, "messages": [{"role": "user", "content": msg}],
                "max_tokens": 3500, "temperature": temp, **opts}, tries=2 if opts else 6)
            break
        except Exception as e:  # noqa: BLE001
            if not opts or not str(e).startswith("HTTP 4"):   # the parameter was refused
                raise
    c = a["choices"][0]
    text = (c["message"].get("content") or "").strip()
    if c.get("finish_reason") not in ("stop", None) or not text:
        raise RuntimeError(f"finish_reason={c.get('finish_reason')}")
    return text, a.get("usage") or {}, bool(opts)


def _ledger(now: int) -> int:
    f = OUT / "ledger.json"
    if not f.exists():
        f.write_text(json.dumps({"start_balance": now, "cap": CAP, "approved": APPROVED,
                                 "started": datetime.now(timezone.utc).isoformat()}))
    return json.loads(f.read_text())["start_balance"]


def probe() -> None:
    """5 calls per unmeasured model, on the probe papers; texts are kept only to read their length
    and are never used. Writes prices.json and dropped.json."""
    base, key, bal, call = _client()
    now = bal()
    start = _ledger(now)
    p = pd.read_parquet(OUT / "papers.parquet")
    p = p[p.role == "probe"].reset_index(drop=True)
    prices, drop = {}, []
    for j, (model, kinds) in enumerate(PROBE.items()):
        if start - now >= CAP:
            sys.exit(f"[humanise] STOP at the cap: spent {start - now}")
        before, rows = now, []
        for i, kind in enumerate(kinds):
            r = p.iloc[(5 * j + i) % len(p)]
            msg, _, temp = message("gen" if kind == "gen" else "hum_human", r.id, r.title,
                                   r.abstract, r.abstract, "H1", r.field)
            try:
                text, usage, opt = _ask(call, base, key, model, msg, temp)
                rows.append({"kind": kind, "ok": True, "words": len(text.split()),
                             "usage": usage, "reasoning_minimal": opt})
            except Exception as e:  # noqa: BLE001
                rows.append({"kind": kind, "ok": False, "error": str(e)[:160]})
        now = bal()
        ok = sum(r["ok"] for r in rows)
        per = (before - now) / max(ok, 1)
        prices[model] = {"points": before - now, "calls": len(rows), "ok": ok,
                         "per_call": round(per, 1), "estimate": ESTIMATE[model], "rows": rows}
        if ok < 3 or per > DROP_FACTOR * ESTIMATE[model]:
            drop.append(model)
        print(f"[humanise] probe {model}: {ok}/{len(rows)} ok, {before - now} points, "
              f"{per:.1f} per call (estimate {ESTIMATE[model]})", flush=True)
    (OUT / "prices.json").write_text(json.dumps(prices, indent=1))
    (OUT / "dropped.json").write_text(json.dumps(drop))
    print(f"[humanise] probe done; spent {start - now}; dropped {drop}")


def _log() -> pd.DataFrame:
    f = OUT / "generations.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return pd.DataFrame(rows, columns=["task_id", "kind", "id", "model", "prompt", "temperature",
                                       "text", "usage", "generated_at"]
                        ).drop_duplicates("task_id", keep="last")


def run(workers: int) -> None:
    base, key, bal, call = _client()
    now = bal()
    start = _ledger(now)
    stop, lock, errs = threading.Event(), threading.Lock(), []

    def one(r, src: str) -> None:
        if stop.is_set():
            return
        msg, i, temp = message(r.kind, r.id, r.title, r.abstract, src, r.prompt, r.field)
        try:
            text, usage, _ = _ask(call, base, key, r.model, msg, temp)
        except Exception as e:  # noqa: BLE001 - one failed text must not lose the rest
            with lock:
                errs.append(f"{r.kind}/{r.model}: {str(e)[:120]}")
                if len(errs) >= 40:
                    stop.set()
            return
        row = {"task_id": r.task_id, "kind": r.kind, "id": r.id, "model": r.model, "prompt": i,
               "temperature": temp, "text": text, "usage": usage,
               "generated_at": datetime.now(timezone.utc).isoformat()}
        with lock, (OUT / "generations.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    t = pd.read_parquet(OUT / "tasks.parquet")
    print(f"[humanise] {len(t)} calls planned; spent so far {start - now}; stops at {CAP}",
          flush=True)
    meter = OUT / "meter.jsonl"
    for kinds in (["gen"], ["hum_ai", "hum_human"]):
        g = _log().set_index("task_id").text
        todo = []
        for r in t[t.kind.isin(kinds) & ~t.task_id.isin(g.index)].sort_values(
                ["model", "pos"]).itertuples():
            src = step2.clean(g.get(f"{r.id}|gen") or "") if r.kind == "hum_ai" else r.abstract
            if src:
                todo.append((r, src))
        chunks = [list(x) for _, x in pd.Series(todo, dtype=object).groupby(
            [r.model for r, _ in todo], sort=False)] if todo else []
        chunks = [c[i:i + CHECK_EVERY] for c in chunks for i in range(0, len(c), CHECK_EVERY)]
        for n, ch in enumerate(chunks):
            if start - now >= CAP or stop.is_set():
                print(f"[humanise] STOP: spent {start - now}, errors {errs[-3:]}", flush=True)
                return
            before, done0 = now, len(_log())
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda a: one(*a), ch))
            now = bal()
            with meter.open("a") as f:
                f.write(json.dumps({"model": ch[0][0].model, "kinds": kinds[0], "calls": len(ch),
                                    "ok": len(_log()) - done0, "points": before - now}) + "\n")
            print(f"[humanise] {kinds[0]} chunk {n + 1}/{len(chunks)} {ch[0][0].model}: "
                  f"{before - now} points; spent {start - now} errors {len(errs)}", flush=True)
    print(f"[humanise] RUN FINISHED spent {start - now}; balance {now}; errors {len(errs)} "
          f"{errs[:4]}", flush=True)


# ------------------------------------------------------------------------------ texts, windows
def texts() -> pd.DataFrame:
    """id, kind (original / gen / hum_ai / hum_human), text, sim, model, prompt, writer."""
    from .academic2 import similarity

    p = pd.read_parquet(OUT / "papers.parquet")
    p = p[(p.role == "stage0") & (p.pos < N_RUN)].set_index("id")
    g = _log()
    g["text"] = g.text.map(step2.clean)
    gen = g[g.kind == "gen"].set_index("id")
    rows = [(i, "original", r.abstract, np.nan, "", "", "") for i, r in p.iterrows()]
    for r in g.itertuples():
        src = p.abstract[r.id] if r.kind == "hum_human" else gen.text.get(r.id)
        sim = similarity(r.text, src) if r.kind != "gen" and src else np.nan
        rows.append((r.id, r.kind, r.text, sim, r.model, str(r.prompt) if r.kind != "gen" else "",
                     gen.model.get(r.id, "")))
    d = pd.DataFrame(rows, columns=["id", "kind", "text", "sim", "model", "prompt", "writer"])
    n = d.text.str.split().str.len()
    odd = d.text.str.contains(r"(?i)\b(?:as an ai|i cannot|i can't|please provide|\[your|\[insert)\b",
                              regex=True)
    # evaluation keeps every humanised AI text; humanised human only at similarity >= 0.4 (17.11)
    low = (d.kind == "hum_human") & (d.sim < step2.MIN_SIM)
    ok = (n >= 40) & ~odd & ~low
    print(f"[humanise] kept {ok.sum()}/{len(d)}; short {(n < 40).sum()}, chat {odd.sum()}, "
          f"humanised human below {step2.MIN_SIM}: {int(low.sum())}")
    return d[ok].reset_index(drop=True)


def make_windows() -> None:
    d = texts()
    d.to_parquet(OUT / "texts.parquet", index=False)
    rows = []
    for r in d.itertuples():
        k = f"{r.kind}|{r.id}"
        for part, tx in (("h0v1", normalise(r.text)), ("h0v2", repair_glue(normalise(r.text)))):
            rows += [(f"{k}|{w.index}", part, w.text) for w in windows(tx, already_normalised=True)]
    w = pd.DataFrame(rows, columns=["key", "part", "text"])
    w.to_parquet(OUT / "fix.parquet", index=False)
    print(f"[humanise] {len(d)} texts -> windows {w.part.value_counts().to_dict()}")


# ------------------------------------------------------------------------------ report
def go(gap: float, lo: float) -> bool:
    """Docs 17.12: the live model catches at least 15 points fewer humanised than unhumanised AI
    texts of the same papers, with the 95 % interval of that gap above 0."""
    return gap >= GO_GAP - 1e-9 and lo > GO_LO


def flags() -> tuple[pd.DataFrame, dict]:
    """Per text: fused score and flag at the 1 % and 5 % points, for A (version 1 windows, live
    rule), V2 (version 2 windows, polished-calibration limit) and Av2 (A on version 2, info)."""
    from .robust import SCORES, cal_table, calibrate
    from .step2 import POLISHED_CAL_MAX
    from .train import threshold_at_fpr

    cal, out, th_all = cal_table(), [], {}
    for name, src, part, live in (("A", "A", "h0v1", True), ("V2", "V2", "h0v2", False),
                                  ("Av2", "A", "h0v2", True)):
        c = calibrate(cal, pd.read_parquet(SCORES / src / "cal.parquet").set_index("key").logit)
        th = dict(c["thresholds"])
        if not live:
            cp = c["fused"](pd.read_parquet(SCORES / src / "calp.parquet").logit.values)
            th[0.01] = max(th[0.01], threshold_at_fpr(cp, POLISHED_CAL_MAX))
            th[0.05] = min(th[0.05], th[0.01])
        x = pd.read_parquet(SCORES / src / f"{part}.parquet")
        s = pd.Series(c["fused"](x.logit.values)).groupby(
            x.key.str.rsplit("|", n=1).str[0].values).mean()
        out.append(pd.DataFrame({"model": name, "key": s.index, "score": s.values,
                                 "flag1": s.values >= th[0.01], "flag5": s.values >= th[0.05]}))
        th_all[name] = {str(k): float(v) for k, v in th.items()}
    f = pd.concat(out, ignore_index=True)
    f[["kind", "id"]] = f.key.str.split("|", expand=True)
    return f, th_all


def _paired(f: pd.DataFrame, ids: list, b: int = 2000) -> dict:
    """Catch on unhumanised (gen) and humanised AI (hum_ai) of the same papers, and the gap with a
    95 % interval from resampling papers."""
    x = f.pivot_table(index="id", columns="kind", values="flag1", aggfunc="first").reindex(ids)
    x = x[["gen", "hum_ai"]].dropna().astype(float)
    if x.empty:
        return {"n": 0}
    g, h = x.gen.values, x.hum_ai.values
    rng = np.random.default_rng(SEED)
    bs = [(g[i] - h[i]).mean() for i in (rng.integers(0, len(x), len(x)) for _ in range(b))]
    lo, hi = np.quantile(bs, [.025, .975])
    return {"n": len(x), "unhumanised": g.mean(), "humanised": h.mean(), "gap": (g - h).mean(),
            "gap_lo": float(lo), "gap_hi": float(hi)}


def report(out: str) -> None:
    f, th = flags()
    d = pd.read_parquet(OUT / "texts.parquet")
    meta = d[d.kind == "hum_ai"].set_index("id")[["model", "prompt", "writer", "sim"]]
    hh = d[d.kind == "hum_human"].set_index("id")[["model", "sim"]]
    ids = sorted(meta.index)
    R = {m: {"all": _paired(f[f.model == m], ids)} for m in ("A", "V2", "Av2")}
    groups = {}
    for w in sorted(meta.writer.unique()):
        groups[f"writer {w}"] = list(meta.index[meta.writer == w])
    for h in sorted(meta.model.unique()):
        groups[f"humaniser {h} ({'seen' if h in SEEN else 'unseen'})"] = list(meta.index[meta.model == h])
    groups["seen humanisers"] = list(meta.index[meta.model.isin(SEEN)])
    groups["unseen humanisers"] = list(meta.index[~meta.model.isin(SEEN)])
    for p in sorted(meta.prompt.unique()):
        groups[f"prompt {p}"] = list(meta.index[meta.prompt == p])
    for lo_, hi_, lab in ((0, .4, "similarity < 0.4"), (.4, .6, "0.4-0.6"), (.6, .8, "0.6-0.8"),
                          (.8, 1.01, "≥ 0.8")):
        groups[f"similarity {lab}"] = list(meta.index[(meta.sim >= lo_) & (meta.sim < hi_)])
    for m in R:
        for k, v in groups.items():
            R[m][k] = _paired(f[f.model == m], v)
    hum = {}
    for m in R:
        x = f[(f.model == m) & (f.kind == "hum_human")].set_index("id")
        o = f[(f.model == m) & (f.kind == "original")].set_index("id")
        hum[m] = {"humanised_human@1": float(x.flag1.mean()), "humanised_human@5": float(x.flag5.mean()),
                  "n": int(len(x)), "original_human@1": float(o.flag1.mean()), "n_original": int(len(o)),
                  "by_humaniser@1": x.flag1.groupby(hh.model.reindex(x.index)).mean().to_dict()}
    a = R["A"]["all"]
    decision = go(a["gap"], a["gap_lo"])
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    L = ["# Humanised AI text, stage 0: the gap on our own texts", "",
         "Rules: docs sections 17.11-17.12 and 17.17. Test-split peS2o papers only; held-out prompts "
         "H5 and H6. A is the live model (2026.12.4) as deployed (version 1 windows, its own "
         "thresholds); V2 is the closest four-class run (version 2 windows, its calibration with "
         "the polished limit); Av2 is A on version 2 windows, for information. Flagged = at each "
         "model's own 1 % point. Nothing from the user's paper is used.", "",
         f"**Go / stop: {'GO' if decision else 'STOP'}.** The live model catches "
         f"{pc(a['unhumanised'])} % of the unhumanised and {pc(a['humanised'])} % of the "
         f"humanised AI abstracts of the same {a['n']} papers: a gap of {pc(a['gap'])} points "
         f"(95 % interval {pc(a['gap_lo'])} to {pc(a['gap_hi'])}). The rule asks for at least "
         f"15 points with the interval above 0.", "",
         "## Paired gap (unhumanised minus humanised AI, same papers)", "",
         "| group | n | A unhumanised | A humanised | A gap (95 % interval) | V2 unhumanised | "
         "V2 humanised | V2 gap (95 % interval) | Av2 humanised |", "|---|---|---|---|---|---|---|---|---|"]
    for k in R["A"]:
        ra, rv, rx = R["A"][k], R["V2"][k], R["Av2"][k]
        if not ra.get("n"):
            continue
        L.append(f"| {k} | {ra['n']} | {pc(ra['unhumanised'])} | {pc(ra['humanised'])} | "
                 f"{pc(ra['gap'])} ({pc(ra['gap_lo'])} to {pc(ra['gap_hi'])}) | "
                 f"{pc(rv['unhumanised'])} | {pc(rv['humanised'])} | {pc(rv['gap'])} "
                 f"({pc(rv['gap_lo'])} to {pc(rv['gap_hi'])}) | {pc(rx['humanised'])} |")
    L += ["", "## How much the humanisers changed the text", "",
          "Similarity to the source (pipeline.academic2.similarity; 1 = unchanged). Words: median.", "",
          "| humaniser | humanised AI: median similarity | below 0.4 | humanised human: median "
          "similarity | human rewrites dropped below 0.4 |", "|---|---|---|---|---|"]
    allh = texts_all()
    for h in sorted(meta.model.unique()):
        ai = meta.sim[meta.model == h]
        hu = allh[(allh.kind == "hum_human") & (allh.model == h)].sim
        L.append(f"| {h} | {ai.median():.2f} | {(ai < .4).sum()} of {len(ai)} | {hu.median():.2f} | "
                 f"{(hu < .4).sum()} of {len(hu)} |")
    L += ["", "## Humanised human text flagged (false flags)", "",
          "| | A | V2 | Av2 |", "|---|---|---|---|",
          f"| humanised human, 1 % point (n {hum['A']['n']}) | "
          + " | ".join(pc(hum[m]["humanised_human@1"]) for m in R) + " |",
          "| humanised human, 5 % point | " + " | ".join(pc(hum[m]["humanised_human@5"]) for m in R) + " |",
          f"| the same papers' original abstracts, 1 % point (n {hum['A']['n_original']}) | "
          + " | ".join(pc(hum[m]["original_human@1"]) for m in R) + " |"]
    for h in sorted(hh.model.unique()):
        L.append(f"| humanised human by {h}, 1 % point | "
                 + " | ".join(pc(hum[m]["by_humaniser@1"].get(h, np.nan)) for m in R) + " |")
    print("\n".join(L))
    with open(f"{out}.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(f"{out}.json", "w") as fh:
        json.dump({"go": decision, "thresholds": th, "gap": R, "humanised_human": hum}, fh,
                  indent=1, default=float)


def texts_all() -> pd.DataFrame:
    """Every humanised text with its similarity, before the evaluation filter (for the change table)."""
    from .academic2 import similarity

    p = pd.read_parquet(OUT / "papers.parquet").set_index("id")
    g = _log()
    g["text"] = g.text.map(step2.clean)
    g = g[g.kind == "hum_human"]
    return g.assign(sim=[similarity(t, p.abstract[i]) for t, i in zip(g.text, g.id)])


def meter() -> pd.DataFrame:
    m = pd.read_json(OUT / "meter.jsonl", lines=True)
    s = m.groupby(["model", "kinds"])[["calls", "ok", "points"]].sum()
    s["per_call"] = (s.points / s.ok.clip(lower=1)).round(1)
    print(s.to_string(), f"\ntotal {int(m.points.sum())} points, {int(m.calls.sum())} calls")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "plan", "probe", "run", "windows", "report", "meter"])
    ap.add_argument("--out", default="reports/humanise_stage0")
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
        {"candidates": candidates, "plan": plan, "windows": make_windows, "meter": meter}[a.cmd]()
