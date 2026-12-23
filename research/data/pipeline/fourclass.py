"""Four-class retraining, stage 1 (docs sections 16 and 16.9).

    python -m pipeline.fourclass candidates          # free: 600 + 100 new dated peS2o papers
    modal run -m pipeline.step2_modal --mode check --out fourclass --max-usd 0.15
    python -m pipeline.fourclass plan                # free: papers and paid calls -> tasks.parquet
    python -m pipeline.fourclass run --pay --limit 30   # PAID pilot (Poe)
    python -m pipeline.fourclass run --pay           # PAID (Poe), resumable, stops itself at CAP
    python -m pipeline.fourclass build               # free: training sets fc4 / fc2, calibration polish

Classes: 0 human, 1 machine-edited human, 2 AI, 3 edited AI. The accusation score is
P(2) + P(3). Every window is built with normaliser version 2 (textnorm.normalise + repair_glue).
Sent to Poe: titles and abstracts of open-access peS2o papers dated up to 2021, and the AI
abstracts made from them; nothing else.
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

OUT = DATASETS / "fourclass"
SEED = 61
N_TRAIN, N_CAL = 600, 100
# step 2's six; then two newer, larger models and the oldest Anthropic model Poe serves (16.8)
MODELS = step2.MODELS + ["claude-sonnet-5.5", "gpt-5.4", "claude-sonnet-4.5"]
MODEL_OPTS = step2.MODEL_OPTS | {"claude-sonnet-5.5": {"reasoning_effort": "minimal"}}
APPROVED, CAP, CHECK_EVERY = 120_000, 115_000, 24
PARA = ("Rewrite the following abstract in your own words, keeping its content and length. "
        "Output only the rewritten abstract.\n\n{src}")
CLASS = {"human": 0, "edited_human": 1, "ai": 2, "edited_ai": 3}


# ------------------------------------------------------------------------------ papers and plan
def candidates() -> None:
    exclude = frozenset(pd.read_parquet(step2.OUT / "candidates.parquet").id.astype(str))
    step2.candidates(out=OUT, n_train=N_TRAIN, n_cal=N_CAL, seed=SEED, exclude=exclude)


# 2026-12-23 pilot (125 calls): points per call claude-sonnet-4.5 538, claude-sonnet-5.5 202,
# gpt-5.4 133; step 2's six 8-47. Even shares would cost about 260,000 points, so these three
# keep their slots only on the first train papers (and the pilot's 5 calibration papers).
EXPENSIVE_UNTIL = {"claude-sonnet-4.5": 80, "claude-sonnet-5.5": 200, "gpt-5.4": 250}
PILOT_CAL = 5


def assign(pos: int, split: str = "train") -> tuple[str, str]:
    """(abstract generator, edit generator): every pair equally often, as in step 2; an expensive
    model past its last paper gives its slot to one of step 2's six."""
    k, c = len(MODELS), step2.MODELS
    gen, edit = MODELS[pos % k], MODELS[(pos + 1 + pos // k) % k]
    until = lambda m: EXPENSIVE_UNTIL.get(m, 10**9) if split == "train" else (  # noqa: E731
        PILOT_CAL if m in EXPENSIVE_UNTIL else 10**9)
    if pos >= until(gen):
        gen = c[pos % len(c)]
    if pos >= until(edit):
        edit = c[(pos + 1 + pos // len(c)) % len(c)]
    return gen, edit


def plan() -> pd.DataFrame:
    c = pd.read_parquet(OUT / "candidates.parquet")
    c = c[~c.id.isin(set(pd.read_parquet(OUT / "overlap.parquet").id))]
    c = pd.concat([c[c.split == "train"].head(N_TRAIN), c[c.split == "calib"].head(N_CAL)])
    c["pos"] = c.groupby("split").cumcount()
    assert (c.split == "train").sum() == N_TRAIN and (c.split == "calib").sum() == N_CAL
    c.to_parquet(OUT / "papers.parquet", index=False)
    t = []
    for r in c.itertuples():
        gen, edit = assign(r.pos, r.split)
        if r.split == "train":
            t += [(r.id, "gen", gen), (r.id, "polish_ai", edit), (r.id, "para_ai", edit)]
        t.append((r.id, "polish_human", edit))
    t = pd.DataFrame(t, columns=["id", "kind", "model"])
    t["task_id"] = t.id + "|" + t.kind
    t = t.merge(c[["id", "split", "pos", "title", "abstract"]], on="id")
    t.to_parquet(OUT / "tasks.parquet", index=False)
    print(t.groupby(["split", "kind", "model"]).size().unstack(fill_value=0).to_string())
    return t


def message(kind: str, id_: str, title: str, abstract: str, src: str) -> tuple[str, int, float]:
    if kind == "para_ai":
        return PARA.format(src=src), 9, [0.7, 1.0][step2._h(SEED, id_, "para") // 100 % 2]
    return step2.message("gen" if kind == "gen" else "polish", id_, title, abstract, src)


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
        ledger.write_text(json.dumps({"start_balance": now, "cap": cap, "approved": APPROVED,
                                      "started": datetime.now(timezone.utc).isoformat()}))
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
        t = t[t.pos < np.where(t.split == "train", limit, max(1, limit // 6))]
    print(f"[fourclass] {len(t)} calls planned; spent so far {start - now}; stops at {cap}",
          flush=True)
    meter = OUT / "meter.jsonl"
    # AI abstracts first: the AI edits start from them. Each chunk holds one generator, so the
    # balance read after it prices that generator.
    for kinds in (["gen"], ["polish_human", "polish_ai", "para_ai"]):
        g = _log().set_index("task_id").text
        todo = []
        for r in t[t.kind.isin(kinds) & ~t.task_id.isin(g.index)].sort_values(
                ["model", "pos"]).itertuples():
            src = g.get(f"{r.id}|gen") if r.kind in ("polish_ai", "para_ai") else r.abstract
            src = step2.clean(src) if r.kind in ("polish_ai", "para_ai") and src else src
            if src:
                todo.append((r, src))
        chunks = [list(x) for _, x in pd.Series(todo, dtype=object).groupby(
            [r.model for r, _ in todo], sort=False)] if todo else []
        chunks = [c[i:i + CHECK_EVERY] for c in chunks for i in range(0, len(c), CHECK_EVERY)]
        for n, ch in enumerate(chunks):
            if start - now >= cap or stop.is_set():
                print(f"[fourclass] STOP: spent {start - now}, errors {errs[-3:]}", flush=True)
                return
            before, done0 = now, len(_log())
            with ThreadPoolExecutor(workers) as ex:
                list(ex.map(lambda a: one(*a), ch))
            now = balance(prov, key)
            with meter.open("a") as f:
                f.write(json.dumps({"model": ch[0][0].model, "kinds": kinds[0], "calls": len(ch),
                                    "ok": len(_log()) - done0, "points": before - now}) + "\n")
            print(f"[fourclass] {kinds[0]} chunk {n + 1}/{len(chunks)} {ch[0][0].model}: "
                  f"{before - now} points; spent {start - now} errors {len(errs)}", flush=True)
    print(f"[fourclass] RUN FINISHED spent {start - now}; errors {len(errs)} {errs[:4]}",
          flush=True)


def meter() -> pd.DataFrame:
    m = pd.read_json(OUT / "meter.jsonl", lines=True)
    s = m.groupby("model")[["calls", "ok", "points"]].sum()
    s["per_call"] = (s.points / s.calls).round(1)
    print(s.to_string(), f"\ntotal {int(m.points.sum())} points, {int(m.calls.sum())} calls")
    return s


# ------------------------------------------------------------------------------ texts and build
def texts() -> pd.DataFrame:
    """New usable texts: id, split, pos, kind, cls, text, sim, model (step 2's filters)."""
    from .academic2 import similarity

    p = pd.read_parquet(OUT / "papers.parquet").set_index("id")
    g = _log()
    g["text"] = g.text.map(step2.clean)
    gen = g[g.kind == "gen"].set_index("id").text
    cls = {"gen": 2, "polish_human": 1, "polish_ai": 3, "para_ai": 3}
    rows = [(i, r.split, r.pos, "original", 0, r.abstract, np.nan, "") for i, r in p.iterrows()
            if r.split == "train"]
    for r in g.itertuples():
        src = p.abstract.get(r.id) if r.kind == "polish_human" else gen.get(r.id)
        sim = similarity(r.text, src) if src and r.kind != "gen" else np.nan
        rows.append((r.id, p.split[r.id], p.pos[r.id], r.kind, cls[r.kind], r.text, sim, r.model))
    d = pd.DataFrame(rows, columns=["id", "split", "pos", "kind", "cls", "text", "sim", "model"])
    n, odd = d.text.str.split().str.len(), d.text.str.contains(
        r"(?i)\b(?:as an ai|i cannot|i can't|please provide|\[your|\[insert)\b", regex=True)
    low = d.kind.str.startswith("polish") & (d.sim < step2.MIN_SIM)
    ok = (n >= 40) & ~odd & ~low
    print(f"[fourclass] kept {ok.sum()}/{len(d)}; short {(n < 40).sum()}, chat {odd.sum()}, "
          f"polish similarity < {step2.MIN_SIM}: {d[low].kind.value_counts().to_dict()}")
    d = d[ok]
    pol = d.kind.str.startswith("polish") & (d.split == "train")
    alone = pol & (d[pol].groupby("id").kind.transform("nunique").reindex(d.index) < 2)
    print(f"[fourclass] polishes without their twin, dropped: {int(alone.sum())}")
    return d[~alone].reset_index(drop=True)


def step2_classes() -> pd.DataFrame:
    """Step 2's training texts with their class (docs 16.9): id, kind, cls, text."""
    t = pd.read_parquet(step2.OUT / "texts.parquet")
    t = t[t.split == "train"].assign(cls=lambda x: x.kind.map(
        {"original": 0, "polish_human": 1, "gen": 2, "polish_ai": 3}))
    m = pd.read_parquet(step2.OUT / "from_modal.parquet")
    m["text"] = m.text.str.replace(r"(?<=\w) ?' ?(s|t|re|ve|ll|d)\b", r"'\1", regex=True)
    # the same broken-edit filter as step2.build
    from .academic2 import similarity

    src = pd.read_parquet(step2.OUT / "to_modal.parquet").set_index(["id", "label"]).text
    m["sim"] = [similarity(x, src[(i, y)]) for x, i, y in zip(m.text, m.id, m.label)]
    bad = set(m.id[(m.text.str.split().str.len() < 30) | (m.sim < 0.15)])
    m = m[~m.id.isin(bad)].rename(columns={"job": "kind"})
    bt = m.kind.isin(["madlad", "opus"])
    m["cls"] = np.where(m.label == 1, 3, np.where(bt, 1, 0))
    x = pd.read_parquet(step2.OUT / "mixed.parquet").rename(columns={"job": "kind"}).assign(cls=3)
    return pd.concat([t[["id", "kind", "cls", "text"]], m[["id", "kind", "cls", "text"]],
                      x[["id", "kind", "cls", "text"]]], ignore_index=True)


def v2_windows(d: pd.DataFrame, name: str) -> pd.DataFrame:
    rows = [(f"{name}:{r.kind}:{r.cls}:{r.id}#{w.index}", r.cls, w.text) for r in d.itertuples()
            for w in windows(repair_glue(normalise(r.text)), already_normalised=True)]
    return pd.DataFrame(rows, columns=["win_id", "label", "text"])


def build() -> None:
    new = texts()
    new.to_parquet(OUT / "texts.parquet", index=False)
    print(new.groupby(["split", "kind"]).agg(n=("id", "size"), sim=("sim", "median"),
          words=("text", lambda s: s.str.split().str.len().median())).to_string())
    s2 = step2_classes()
    w = pd.concat([v2_windows(s2, "step2"),
                   v2_windows(new[new.split == "train"], "fourclass")], ignore_index=True)
    w["role"] = "ft"
    live = pd.read_parquet(DATASETS / "finetune_reduced" / "ft_data.parquet")
    live = live.assign(label=live.label * 2, text=live.text.map(repair_glue))
    o = pd.concat([live, w[live.columns]], ignore_index=True)
    assert o.win_id.is_unique and set(o.label) == {0, 1, 2, 3}
    for name, lab in (("fc4", o.label), ("fc2", (o.label >= 2).astype(int))):
        (DATASETS / name).mkdir(exist_ok=True)
        o.assign(label=lab).to_parquet(DATASETS / name / "ft_data.parquet", index=False)
    f = o[o.role == "ft"]
    print(f"[fourclass] ft windows {len(f)} by class {f.label.value_counts().sort_index().to_dict()}"
          f"; monitor {int((o.role == 'monitor').sum())}")
    old = pd.read_parquet(step2.OUT / "extra_windows.parquet")
    old["text"] = old.text.map(repair_glue)
    c = new[(new.split == "calib") & (new.kind == "polish_human")]
    c = v2_windows(c, "fourclasscal").assign(part="calp")
    e = pd.concat([old, c[["win_id", "part", "text"]]], ignore_index=True)
    e.to_parquet(OUT / "extra_windows.parquet", index=False)
    print(f"[fourclass] polished calibration humans: {len(old)} + {len(c)} windows")


# ------------------------------------------------------------------------------ choosing report
VARIANTS = {"V0": "binary control, lr 2e-5", "V1": "four-class, lr 2e-5",
            "V2": "four-class, lr 5e-5", "V3": "four-class + contrastive, lr 2e-5"}
RECIPES = {"V0": {"data": "fc2", "num_labels": 2, "lr": 2e-5},
           "V1": {"data": "fc4", "num_labels": 4, "lr": 2e-5},
           "V2": {"data": "fc4", "num_labels": 4, "lr": 5e-5},
           "V3": {"data": "fc4", "num_labels": 4, "lr": 2e-5, "balanced": True, "supcon": 0.1}}
INFO = ("Av2",)        # the live model's weights scored on version 2 windows, outside the rule
KINDS = {"direct_prompt": "Unedited AI", "paraphrase_polish_llm": "Polished AI",
         "paraphrase_back_translation_llm": "Back-translated AI",
         "paraphrase_dipper_llm": "DIPPER-paraphrased AI", "prompt_few_shot": "AI from example abstracts",
         "prompt_SICO": "SICO-prompted AI", "paraphrase_polish_human": "Polished human"}


def checks(r: dict, live: dict) -> dict[str, bool]:
    """Section 16.4: section 14.11's checks plus polished AI."""
    k, lk = r["kinds@1"], live["kinds@1"]
    return step2.blend_checks(r, live) | {
        "polished AI ≥ live − 3 points":
            k["paraphrase_polish_llm"] >= lk["paraphrase_polish_llm"] - 0.03 - 1e-9}


def pick(R: dict) -> str | None:
    ok = [v for v in VARIANTS if v in R and all(R[v]["checks"].values())]
    return max(ok, key=lambda v: R[v]["edited_ai@1"]) if ok else None


def report(names: list[str], out: str) -> None:
    R, meta = step2.measure(names, live_rule=("A", *INFO))
    for n in R:
        R[n]["checks"] = checks(R[n], R["A"])
    best = pick(R)
    pc = lambda q: f"{100 * q:.1f}"  # noqa: E731
    ci = lambda q: f"{100 * q[0]:+.1f} to {100 * q[1]:+.1f}"  # noqa: E731
    row = lambda lab, fn: f"| {lab} | " + " | ".join(fn(R[n]) for n in R) + " |"  # noqa: E731
    yn = lambda b: "yes" if b else "**no**"  # noqa: E731
    pol = (meta.kind == "paraphrase_polish_human").values
    cnt = meta.kind.value_counts()
    L = ["# Four-class retraining, stage 1: choosing part only", "",
         f"Rules: docs sections 16.4 and 16.9. Eligible and chosen: **{best or 'none'}**. "
         "A is the live model (2026.12.4) as deployed; Av2 is the same weights on version 2 "
         "windows, for information. % flagged as AI at each model's own 1 % point unless stated. "
         "No final-test text and no test set B was scored.", "",
         "| | " + " | ".join(R) + " |", "|" + "---|" * (len(R) + 1),
         row("what", lambda r: ""),
         row(f"**polished human** (n {pol.sum()})", lambda r: pc(r["polished@1"])),
         row("95 % interval", lambda r: f"{pc(r['polished@1_ci'][0])} to {pc(r['polished@1_ci'][1])}"),
         row("**edited AI, mean of six kinds**", lambda r: pc(r["edited_ai@1"])),
         row("change against live, 95 % interval", lambda r: ci(r["edited_gain_ci"])),
         row("**unedited AI**", lambda r: pc(r["kinds@1"]["direct_prompt"])),
         row("change against live, 95 % interval", lambda r: ci(r["unedited_change_ci"]))]
    L[6] = "| what | " + " | ".join(VARIANTS.get(n, "live" if n == "A" else "live, v2")
                                   for n in R) + " |"
    L += [row(f"{lab} (n {cnt[k]})", lambda r, k=k: pc(r["kinds@1"][k]))
          for k, lab in KINDS.items() if k in cnt and k not in ("paraphrase_polish_human",)]
    L += [row(f"{k} (n {cnt[k]})", lambda r, k=k: pc(r["kinds@1"][k]))
          for k in sorted(cnt.index) if k not in KINDS]
    L += [row("polished human, without the polish limit on the threshold",
              lambda r: pc(r["polished_plain@1"])),
          row("polished human, 5 % point", lambda r: pc(r["polished@5"])),
          row("our own polished calibration texts", lambda r: pc(r["own_cal_polished@1"])),
          row("RAID abstracts (choose half), AUROC", lambda r: f"{r['raid']['auroc']:.4f}"),
          row("RAID AI caught", lambda r: pc(r["raid"]["tpr1"])),
          row("RAID human, 1 % point", lambda r: pc(r["raid"]["fpr1"])),
          row("RAID human, 5 % point", lambda r: pc(r["raid"]["fpr5"]))]
    L += [row(c, lambda r, c=c: yn(r["checks"][c])) for c in R["A"]["checks"]]
    L += [row("**eligible (every check)**", lambda r: "yes" if all(r["checks"].values()) else "no"),
          ""]
    for kind, lab in KINDS.items():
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
        json.dump({"chosen": best, "variants": VARIANTS, "recipes": RECIPES, "models": R}, f,
                  indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["candidates", "plan", "run", "meter", "build", "report"])
    ap.add_argument("--names", default="V0,V1,V2,V3,Av2")
    ap.add_argument("--out", default="reports/fourclass_choose")
    ap.add_argument("--pay", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--cap", type=int, default=CAP)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "run":
        if not a.pay:
            sys.exit("Paid: add --pay.")
        if a.cap > CAP:
            sys.exit(f"--cap above {CAP}")
        run(a.limit, a.cap, a.workers)
    elif a.cmd == "report":
        report(a.names.split(","), a.out)
    else:
        {"candidates": candidates, "plan": plan, "meter": meter, "build": build}[a.cmd]()
