"""Second academic fine-tune: dated human papers, polished / rewritten / paraphrased /
back-translated text, and section-style generations from current models (English only).

    python -m pipeline.academic2 humans                 # free: dated peS2o papers -> DOCS/pes2o_x.parquet
    python -m pipeline.academic2 plan                   # free: task list -> DATASETS/academic2/tasks.parquet
    python -m pipeline.academic2 run --pay [--kinds ..] [--per-kind N] [--cap 340000]   # PAID (Poe)
    python -m pipeline.academic2 extract                # free: generations -> DOCS/acad2.parquet

Human side: only text whose date proves it predates LLM writing tools. peS2o papers with a
`created` date up to 2021-12-31 (stratified by year, 40 % from 2010 or earlier) and theses.fr
English abstracts (defended before 2022). Every human text keeps its year.

Kinds (label in brackets):
    original   [human]  a dated human paragraph as written
    polish     [human]  the same paragraph lightly edited by an LLM: grammar, spelling, fluency
                        only, no new content. Kept only if it stays close to the original
                        (word-level similarity >= POLISH_MIN_SIM); otherwise dropped.
    rewrite    [AI]     the same paragraph thoroughly rewritten by an LLM
    paraphrase [AI]     an existing AI academic text (2026-12-04 batch) paraphrased by another model
    backtrans  [AI]     an existing AI academic text translated to Portuguese or German and back
                        (two calls; only the final English text is kept)
    section    [AI]     a section of a paper / thesis written from a dated paper's title and abstract
Every text inherits its source paper's group_id, so it lands in that paper's split. grok-4.3
stays a held-out generator (test-side papers only).

What is sent to Poe: paragraphs, titles and abstracts of open-access peS2o papers, theses.fr
English abstracts (public), and our own earlier generations. Nothing else. The Poe key is read
from the environment and never printed or written (pipeline.generate_api.call).
Cap: the run stops once the Poe balance has dropped by --cap points since the first paid call
of this job (DATASETS/academic2/ledger.json); balance is read every CHECK_EVERY calls.
"""
from __future__ import annotations

import argparse
import difflib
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

from .paths import DATASETS, DOCS, RAW, ensure_dirs
from .splits import UNSEEN_FIELDS, base_split

OUT = DATASETS / "academic2"
SEED = 41
CUTOFF = "2021-12-31"
YEAR_BANDS = [((1900, 2000), 250), ((2001, 2010), 350), ((2011, 2015), 350), ((2016, 2021), 550)]
TRAIN_GENS = ["gpt-5.4", "gpt-5.4-mini", "claude-sonnet-5.5", "claude-haiku-5.5",
              "gemini-3.8-flash", "qwen3.8-flash"]
# assignment weights: the 2026-12-10 pilot measured claude-sonnet-5.5 and gpt-5.4 at 5-10x the
# points per text of the others, so they get fewer tasks (all six stay represented)
WEIGHTS = {"claude-haiku-5.5": 3, "gemini-3.8-flash": 3, "gpt-5.4-mini": 3,
           "qwen3.8-flash": 2, "claude-sonnet-5.5": 1, "gpt-5.4": 1}
CYCLE = [m for m in TRAIN_GENS for _ in range(WEIGHTS[m])]
PRIORITY = ["polish", "rewrite", "backtrans", "paraphrase", "section_heldout", "section"]
HELD_OUT_GEN = "grok-4.3"
MODEL_OPTS = {"gemini-3.8-flash": {"reasoning_effort": "minimal"},
              "claude-haiku-5.5": {"reasoning_effort": "minimal"},
              "claude-sonnet-5.5": {"reasoning_effort": "minimal"}}
POLISH_MIN_SIM = 0.6
CHECK_EVERY = 24
# default task counts (sized from the 2026-12-04 cost record; the pilot refines them)
COUNTS = {"polish": 800, "rewrite": 400, "paraphrase": 500, "backtrans": 400,
          "section": 1500, "section_heldout": 120}


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha1("|".join(map(str, parts)).encode())
                                     .hexdigest()[:8], 16))


# ------------------------------------------------------------------------------ human side
def humans(n_target: int = 1500) -> pd.DataFrame:
    """Dated peS2o papers not already in the corpus, created <= 2021-12-31, year-stratified."""
    from .extract import _finish, _local
    from .lang import is_english

    have = set(pd.read_parquet(DOCS / "pes2o_meta.parquet").id.astype(str))
    rows = []
    for path in _local("pes2o"):
        with gzip.open(path, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                meta = r.get("metadata") or {}
                created = str(r.get("created") or meta.get("created") or "")[:10]
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", created) or created > CUTOFF:
                    continue
                y = int(created[:4])
                if y < 1900 or str(r["id"]) in have or len(r["text"].split()) < 1500:
                    continue
                fos = meta.get("s2fieldsofstudy") or meta.get("extfieldsofstudy") or ["unknown"]
                rows.append({"id": str(r["id"]), "created": created, "year": y,
                             "field": str(fos[0]).lower().replace(" ", "_"), "text": r["text"]})
    d = pd.DataFrame(rows).drop_duplicates("id")
    d = d[d.text.str[:4000].map(is_english)]
    d = d.sample(frac=1.0, random_state=SEED)
    parts = []
    for (lo, hi), k in YEAR_BANDS:
        g = d[(d.year >= lo) & (d.year <= hi)]
        parts.append(g.groupby("field").head(max(1, k // 12)).head(k)
                     if len(g) > k else g)
    d = pd.concat(parts)
    print(f"[academic2] dated papers: {len(d)}; by year band: "
          f"{d.year.map(_band).value_counts().sort_index().to_dict()}", flush=True)
    out = pd.DataFrame({
        "doc_id": "pes2o_x:" + d.id, "source": "pes2o_x", "domain": "pes2o:" + d.field,
        "academic": True, "label": 0, "generator": "human", "attack": "none",
        "group_id": "pes2o:" + d.id, "bench_split": "", "year": d.year.astype(int),
        "text": d.text})
    d[["id", "created", "field"]].to_parquet(DOCS / "pes2o_x_meta.parquet", index=False)
    return _finish(out, "pes2o_x")


def _band(y: int) -> str:
    return ("<=2000" if y <= 2000 else "2001-2010" if y <= 2010 else
            "2011-2015" if y <= 2015 else "2016-2021" if y <= 2021 else ">=2022")


def _paragraphs(text: str) -> list[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in text.split("\n\n")]
    out = []
    for i, p in enumerate(paras):
        w = p.split()
        if i < 2 or not 110 <= len(w) <= 300:          # skip title and abstract
            continue
        letters = sum(c.isalpha() for c in p) / max(len(p), 1)
        if letters < 0.72 or re.search(r"(Fig\.|Table \d|\[\d+\]){3,}", p):
            continue
        out.append(p)
    return out


# ------------------------------------------------------------------------------ prompts
def prompt(kind: str, src: str, rng: np.random.Generator, meta: dict) -> list[str]:
    """One message per call (backtrans has two; the second gets the first's answer)."""
    if kind == "polish":
        return ["Lightly edit the following paragraph from an academic paper. Fix grammar, "
                "spelling, punctuation and awkward phrasing only. Keep the author's wording, "
                "structure, terminology, citations and length; change as little as possible "
                "and add no new content. Output only the edited paragraph.\n\n" + src]
    if kind == "rewrite":
        return ["Rewrite the following paragraph from an academic paper thoroughly in your own "
                "words, as formal academic prose of about the same length. Keep the meaning, but "
                "change the wording and sentence structure throughout. Do not use headings, "
                "lists or markdown. Output only the rewritten paragraph.\n\n" + src]
    if kind == "paraphrase":
        return ["Paraphrase the following academic text so that it reads naturally and "
                "differs in wording and sentence structure from the original, keeping its "
                "meaning and length. Plain prose, no headings, lists or markdown. Output only "
                "the paraphrase.\n\n" + src]
    if kind == "backtrans":
        lang = meta["via"]
        return [f"Translate the following academic text into {lang}. Output only the "
                f"translation.\n\n" + src,
                f"Translate the following {lang} academic text into English. Output only the "
                f"translation.\n\n{{prev}}"]
    if kind in ("section", "section_heldout"):
        from .generate import make_prompt
        msg, _ = make_prompt(meta["title"], meta["abstract"], rng)
        n = meta["words"]
        if n != 550:
            msg = msg.replace("about 550 words", f"about {n} words (one or two paragraphs)")
        return [msg]
    raise ValueError(kind)


# ------------------------------------------------------------------------------ plan
def plan(counts: dict[str, int] = COUNTS) -> pd.DataFrame:
    from .lang import is_english

    tasks = []
    # human paragraphs: pes2o_x (dated) + theses.fr (dated, English)
    px = pd.read_parquet(DOCS / "pes2o_x.parquet")
    th = pd.read_parquet(DOCS / "theses_fr.parquet")
    th = th[(th.year <= 2021) & th.text.map(is_english)]
    paras = []
    for d in px.itertuples():
        ps = _paragraphs(d.text)
        if ps:
            p = ps[int(_rng("para", d.doc_id).integers(len(ps)))]
            paras.append((d.doc_id, d.group_id, d.domain, int(d.year), p))
    for d in th.itertuples():
        if 110 <= len(d.text.split()) <= 300:
            paras.append((d.doc_id, d.group_id, d.domain, int(d.year), d.text))
    paras = pd.DataFrame(paras, columns=["src_doc", "group_id", "domain", "year", "src"])
    paras = paras[paras.src.map(is_english)]
    paras = paras[~paras.domain.isin(UNSEEN_FIELDS) | (paras.group_id.map(base_split) != "train")]
    paras = paras.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(f"[academic2] candidate human paragraphs: {len(paras)} "
          f"(years {paras.year.map(_band).value_counts().sort_index().to_dict()})", flush=True)
    pol = paras.head(counts["polish"])
    for i, r in enumerate(pol.itertuples()):
        tasks.append({"kind": "polish", "model": CYCLE[i % len(CYCLE)], **r._asdict()})
    for i, r in enumerate(pol.head(counts["rewrite"]).itertuples()):
        tasks.append({"kind": "rewrite", "model": CYCLE[(i + 5) % len(CYCLE)],
                      **r._asdict()})
    # AI sources for paraphrase / back-translation: the 2026-12-04 batch (training generators)
    ai = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("localgen_*.parquet"))
                    if "grok" not in p.name and "phi" not in p.name and "qwen2.5" not in p.name])
    ai = ai[ai.text.str.split().str.len() >= 120].sample(frac=1.0, random_state=SEED)
    ai["src"] = ai.text.str.split().str[:300].str.join(" ")    # one or two paragraphs
    k1, k2 = counts["paraphrase"], counts["backtrans"]
    for i, r in enumerate(ai.head(k1 + k2).itertuples()):
        kind = "paraphrase" if i < k1 else "backtrans"
        gens = [g for g in CYCLE if g != r.generator]
        tasks.append({"kind": kind, "model": gens[i % len(gens)], "src_doc":
                      f"localgen:{r.generator}:{r.paper_id}", "group_id": r.group_id,
                      "domain": r.domain, "year": 2026, "src": r.src,
                      "via": ["Portuguese", "German"][i % 2] if kind == "backtrans" else "",
                      "src_generator": r.generator})
    # sections from dated papers (pes2o_x title + abstract)
    px = px.assign(split=px.group_id.map(base_split))
    p = px.text.str.split("\n\n")
    px = px.assign(title=p.str[0].str.strip(), abstract=p.str[1].str.strip())
    px = px[px.title.str.len().between(15, 300) & (px.abstract.str.split().str.len() >= 60)]
    px["abstract"] = px.abstract.str.split().str[:350].str.join(" ")
    seen = px[~px.domain.isin(UNSEEN_FIELDS)].sample(frac=1.0, random_state=SEED + 1)
    for i, r in enumerate(seen.head(counts["section"]).itertuples()):
        tasks.append(_section_task(r, CYCLE[i % len(CYCLE)], "section"))
    held = px[(px.split == "test") | px.domain.isin(UNSEEN_FIELDS)]
    held = held.sample(frac=1.0, random_state=SEED + 2)
    for r in held.head(counts["section_heldout"]).itertuples():
        tasks.append(_section_task(r, HELD_OUT_GEN, "section_heldout"))
    t = pd.DataFrame(tasks).drop(columns=["Index"], errors="ignore")
    t["task_id"] = [hashlib.sha1(f"{a}|{b}|{c}".encode()).hexdigest()[:16]
                    for a, b, c in zip(t.kind, t.model, t.src_doc)]
    t = t.drop_duplicates("task_id")
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "tasks.parquet", index=False)
    print(t.groupby(["kind", "model"]).size().unstack(fill_value=0).to_string())
    return t


def _section_task(r, model: str, kind: str) -> dict:
    rng = _rng("words", r.doc_id, model)
    words = 550 if rng.random() >= 0.5 else int(rng.choice([80, 150, 250]))
    return {"kind": kind, "model": model, "src_doc": r.doc_id, "group_id": r.group_id,
            "domain": r.domain, "year": int(r.year), "src": "", "title": r.title,
            "abstract": r.abstract, "words": words}


# ------------------------------------------------------------------------------ run (paid)
def run(kinds: list[str], per_kind: int | None, cap: int, workers: int) -> None:
    from .generate_api import balance, call, provider

    prov, base, key = provider()
    if prov != "poe":
        sys.exit("The cap is only enforceable on Poe.")
    t = pd.read_parquet(OUT / "tasks.parquet")
    t = t[t.kind.isin(kinds)]
    if per_kind:
        t = t.groupby(["kind", "model"]).head(per_kind)
    log = OUT / "generations.jsonl"
    done = {json.loads(x)["task_id"] for x in log.read_text().splitlines()} if log.exists() else set()
    t = t.assign(_p=t.kind.map(PRIORITY.index)).sort_values("_p", kind="stable")
    todo = [r for r in t.itertuples() if r.task_id not in done]
    ledger = OUT / "ledger.json"
    now = balance(prov, key)
    if not ledger.exists():
        ledger.write_text(json.dumps({"start_balance": now, "cap": cap,
                                      "started": datetime.now(timezone.utc).isoformat()}))
    start = json.loads(ledger.read_text())["start_balance"]
    print(f"[academic2] {len(todo)} to do ({len(done)} done); spent so far {start - now}; "
          f"cap {cap}", flush=True)
    if start - now >= cap:
        print("[academic2] CAP ALREADY REACHED")
        return
    stop, lock, errs = threading.Event(), threading.Lock(), []

    def ask(model: str, msg: str, temp: float, max_tokens: int) -> tuple[str, dict]:
        body = {"model": model, "messages": [{"role": "user", "content": msg}],
                "max_tokens": max_tokens, "temperature": temp, **MODEL_OPTS.get(model, {})}
        r = call(f"{base}/chat/completions", key, body)
        c = r["choices"][0]
        return (c["message"].get("content") or "").strip(), {
            "finish_reason": c.get("finish_reason"), "usage": r.get("usage"),
            "model_returned": r.get("model")}

    def one(r) -> None:
        if stop.is_set():
            return
        rng = _rng(r.task_id)
        meta = {"via": getattr(r, "via", ""), "title": getattr(r, "title", ""),
                "abstract": getattr(r, "abstract", ""), "words": getattr(r, "words", 550)}
        temp = 0.3 if r.kind == "polish" else float(rng.choice([0.7, 0.9, 1.0]))
        try:
            msgs, prev, calls = prompt(r.kind, r.src, rng, meta), "", []
            for m in msgs:
                text, info = ask(r.model, m.replace("{prev}", prev), temp, 3000)
                calls.append(info)
                if info["finish_reason"] != "stop" or not text:
                    raise RuntimeError(f"finish_reason={info['finish_reason']}")
                prev = text
        except Exception as e:  # noqa: BLE001
            with lock:
                errs.append(f"{r.kind}/{r.model}: {str(e)[:120]}")
                if len(errs) >= 25:
                    stop.set()
            return
        row = {"task_id": r.task_id, "kind": r.kind, "model": r.model, "src_doc": r.src_doc,
               "text": prev, "calls": calls, "temperature": temp,
               "generated_at": datetime.now(timezone.utc).isoformat()}
        with lock, log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    for i in range(0, len(todo), CHECK_EVERY):
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo[i:i + CHECK_EVERY]))
        now = balance(prov, key)
        n = sum(1 for _ in log.open()) if log.exists() else 0
        print(f"[academic2] done {n} spent {start - now} errors {len(errs)}", flush=True)
        if start - now >= cap:
            print("[academic2] CAP REACHED, stopping")
            break
        if stop.is_set():
            print("[academic2] too many errors, stopping:", errs[-3:])
            break
    if errs:
        print("[academic2] errors:", len(errs), errs[:5])


# ------------------------------------------------------------------------------ extract
def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower().split(), b.lower().split(),
                                   autojunk=False).ratio()


def extract() -> pd.DataFrame:
    from .extract import _finish, strip_md
    from .lang import is_english

    # the pilot ran on the first plan (equal model weights); its tasks stay valid
    t = pd.concat([pd.read_parquet(OUT / f) for f in ("tasks_pilot.parquet", "tasks.parquet")
                   if (OUT / f).exists()]).drop_duplicates("task_id").set_index("task_id")
    g = pd.DataFrame([json.loads(x) for x in (OUT / "generations.jsonl").read_text().splitlines()])
    g = g.drop_duplicates("task_id", keep="last").join(t[["src", "group_id", "domain", "year"]],
                                                       on="task_id")
    g["text"] = strip_md(g.text)
    g["sim"] = [similarity(a, b) if k == "polish" else np.nan
                for a, b, k in zip(g.text, g.src, g.kind)]
    n0 = len(g)
    drop_pol = (g.kind == "polish") & (g.sim < POLISH_MIN_SIM)
    g = g[~drop_pol & (g.text.str.split().str.len() >= 40) & g.text.map(is_english)]
    print(f"[academic2] generations kept {len(g)}/{n0} (polish dropped as too heavy: "
          f"{int(drop_pol.sum())})", flush=True)
    attack = {"polish": "llm_polish_light", "rewrite": "llm_rewrite",
              "paraphrase": "llm_paraphrase", "backtrans": "back_translation",
              "section": "none", "section_heldout": "none"}
    ai = pd.DataFrame({
        "doc_id": "acad2:" + g.kind + ":" + g.model + ":" + g.src_doc, "source": "acad2",
        "domain": g.domain, "academic": True, "label": np.where(g.kind == "polish", 0, 1),
        "generator": np.where(g.kind == "polish", "human", g.model), "attack": g.kind.map(attack),
        "group_id": g.group_id, "bench_split": "", "year": np.where(g.kind == "polish", g.year, 2026),
        "text": g.text, "polisher": np.where(g.kind == "polish", g.model, ""),
        "polish_sim": g.sim})
    # the original paragraphs the polish / rewrite tasks started from (human, dated)
    pr = t[t.kind.isin(["polish", "rewrite"])].drop_duplicates("src_doc")
    orig = pd.DataFrame({
        "doc_id": "acad2:original:" + pr.src_doc, "source": "acad2", "domain": pr.domain,
        "academic": True, "label": 0, "generator": "human", "attack": "none",
        "group_id": pr.group_id, "bench_split": "", "year": pr.year.astype(int), "text": pr.src,
        "polisher": "", "polish_sim": np.nan})
    out = pd.concat([ai, orig], ignore_index=True)
    out[["doc_id", "polisher", "polish_sim"]].to_parquet(DOCS / "acad2_meta.parquet", index=False)
    return _finish(out.drop(columns=["polisher", "polish_sim"]), "acad2")


# ------------------------------------------------------------------------------ leak check
def leakcheck() -> pd.DataFrame:
    """Drop-list of academic2 / pes2o_x documents with an exact or near-duplicate window in an
    academic benchmark text (RAID abstracts, DetectRL arXiv, MAGE SciGen / PubMedQA), so no
    benchmark text reaches training. Reads benchmark texts from <SSD>/bench_cache."""
    from .bench import data, detectrl_domain
    from .bench.leak import LeakIndex, exact_hash, signature
    from .paths import SSD
    from .textnorm import normalise, windows

    cache = SSD / "bench_cache"
    parts = []
    r = data.load("raid_slice", cache, sample=None, files=10)
    parts.append(r[r.domain == "abstracts"].assign(b="raid_slice"))
    m = data.load("mage", cache, sample=None)
    parts.append(m[m.domain.isin(["sci_gen", "pubmed"])].assign(b="mage"))
    d = data.load("detectrl", cache, sample=None)
    dom = detectrl_domain.domains(cache).set_index("text_id").domain
    d = d[d.text_id.map(dom).fillna("").isin(["arxiv", ""])]
    parts.append(d.assign(b="detectrl"))
    bt = pd.concat(parts, ignore_index=True).drop_duplicates("text")
    ws, lab = [], []
    for t, b in zip(bt.text, bt.b):
        for w in windows(normalise(t), already_normalised=True):
            ws.append(w.text)
            lab.append(b)
    print(f"[academic2] benchmark index: {len(bt)} texts, {len(ws)} windows", flush=True)
    idx = LeakIndex(np.array([exact_hash(w) for w in ws], dtype=np.uint64),
                    np.stack([signature(w) for w in ws]), np.array(lab))
    docs = pd.concat([pd.read_parquet(DOCS / f"{s}.parquet") for s in ("pes2o_x", "acad2")
                      if (DOCS / f"{s}.parquet").exists()], ignore_index=True)
    hit = []
    for doc_id, t in zip(docs.doc_id, docs.text):
        for w in windows(normalise(t), already_normalised=True):
            ex, near = idx.check_window(w.text)
            if ex or near:
                hit.append((doc_id, ex or near))
                break
    out = pd.DataFrame(hit, columns=["doc_id", "bench"])
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "bench_overlap.parquet", index=False)
    print(f"[academic2] docs checked {len(docs)}; overlapping a benchmark text: {len(out)} "
          f"{out.bench.value_counts().to_dict()}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["humans", "plan", "run", "extract", "leakcheck"])
    ap.add_argument("--kinds", default="polish,rewrite,paraphrase,backtrans,section,section_heldout")
    ap.add_argument("--per-kind", type=int, default=None, help="pilot: tasks per (kind, model)")
    ap.add_argument("--cap", type=int, default=340_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pay", action="store_true")
    a = ap.parse_args()
    ensure_dirs()
    if a.step == "humans":
        humans()
    elif a.step == "plan":
        plan()
    elif a.step == "extract":
        extract()
    elif a.step == "leakcheck":
        leakcheck()
    else:
        if not a.pay:
            sys.exit("Generation is paid: pass --pay.")
        if a.cap > 350_000:
            sys.exit("The approved cap is 350,000 points.")
        run(a.kinds.split(","), a.per_kind, a.cap, a.workers)


if __name__ == "__main__":
    main()
