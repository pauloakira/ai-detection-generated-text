"""Step 1d: generate academic AI text through an OpenAI-compatible API (Poe, or OpenRouter).

Same prompts, papers and pairing as pipeline.generate; only titles and abstracts of
open-access peS2o papers are sent.

    python -m pipeline.generate_api --list                      # text models (free call)
    python -m pipeline.generate_api --balance                   # (free call)
    python -m pipeline.generate_api --model <id> --n 5 --pay    # PAID: pilot
    python -m pipeline.generate_api --model <id> --n 300 [--held-out] --pay

Nothing is billed without --pay. Every text is appended to datasets/raw/api_<key>.jsonl as it
arrives (resumable per text), then written to localgen_<key>.parquet. On Poe the run stops
once the balance has dropped by --cap points since the first paid run (api_ledger.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .generate import make_prompt, pick_papers
from .paths import RAW, ensure_dirs
from .splits import UNSEEN_GENERATORS

POE_BALANCE = "https://api.poe.com/usage/current_balance"
TEMPS = (0.7, 0.9, 1.0)
CHECK_EVERY = 20  # texts between balance reads
MIN_WORDS = 40  # shorter answers are refusals
SHORT_SHARE, SHORT_WORDS = 0.4, (80, 150, 250)
# reasoning models spend max_tokens on hidden reasoning; measured in the 2026-12-04 pilot
MODEL_OPTS = {"gemini-3.8-flash": {"reasoning_effort": "minimal"},
              "claude-haiku-5.5": {"reasoning_effort": "minimal"},
              "claude-sonnet-5.5": {"reasoning_effort": "minimal"}}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # never forward the key to another host
        return None


_open = urllib.request.build_opener(_NoRedirect).open


def provider() -> tuple[str, str, str]:
    for name, var, url in (("poe", "POE_API_KEY", "https://api.poe.com/v1"),
                           ("openrouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")):
        key = re.sub(r"\x1b\[[A-Za-z0-9~]", "", os.environ.get(var, "")).strip()
        if key:
            return name, url, key
    sys.exit("Set POE_API_KEY or OPENROUTER_API_KEY.")


def call(url: str, key: str, body: dict | None = None, tries: int = 6) -> dict:
    """JSON request with exponential backoff on 429/5xx/network errors. Never logs headers."""
    data = json.dumps(body).encode() if body else None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data, {"Authorization": f"Bearer {key}",
                                                     "Content-Type": "application/json"})
            with _open(req, timeout=180) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429) and e.code < 500:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
            err = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = type(e).__name__
        time.sleep(min(60, 2**k) + np.random.random())
    raise RuntimeError(f"gave up after {tries} tries ({err})")


def balance(prov: str, key: str) -> int | None:
    return int(call(POE_BALANCE, key)["current_point_balance"]) if prov == "poe" else None


def prompt_for(model_key: str, p) -> tuple[str, str, float]:
    seed = int(hashlib.sha1(f"{model_key}|{p.doc_id}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    msg, tag = make_prompt(p.title, p.abstract, rng)
    if rng.random() < SHORT_SHARE:  # short passages: the app also scores 60-200-word text
        n = int(rng.choice(SHORT_WORDS))
        msg = msg.replace("about 550 words", f"about {n} words (one or two paragraphs)")
        tag += f"|words={n}"
    else:
        tag += "|words=550"
    return msg, tag, float(rng.choice(TEMPS))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--held-out", action="store_true")
    ap.add_argument("--informal", action="store_true", help="everyday-topic tasks (pipeline.informal)")
    ap.add_argument("--no-temperature", action="store_true", help="model rejects temperature")
    ap.add_argument("--max-new", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=29)
    ap.add_argument("--cap", type=int, default=300_000)
    ap.add_argument("--pay", action="store_true", help="allow paid calls")
    a = ap.parse_args()
    prov, base, key = provider()
    if a.list:
        for m in call(f"{base}/models", key)["data"]:
            arch = m.get("architecture") or {}
            if (arch.get("output_modalities") or ["text"])[0] == "text":
                print(m["id"], m.get("owned_by", ""), json.dumps(m.get("pricing")))
        return
    if a.balance:
        print(balance(prov, key))
        return
    if not a.model or not a.pay:
        sys.exit("Generation is paid: pass --model and --pay.")
    if prov != "poe":
        sys.exit("The spending cap is only enforceable on Poe; OpenRouter runs are not enabled "
                 "until a cap for them is agreed.")
    ensure_dirs()
    mkey = re.sub(r"[^a-z0-9.]+", "-", a.model.lower()).strip("-")
    if a.held_out != (mkey in UNSEEN_GENERATORS["localgen"]):
        sys.exit(f"--held-out must agree with splits.UNSEEN_GENERATORS for {mkey}")
    pre = "inf_" if a.informal else ""
    log = RAW / f"api_{pre}{mkey}.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {r["paper_id"] for r in rows if r["finish_reason"] == "stop"}  # truncated: redo
    seed = a.seed + int(hashlib.sha1(mkey.encode()).hexdigest()[:6], 16)  # papers differ per model
    if a.informal:
        from .informal import tasks
        papers = tasks(a.n, mkey, a.held_out, a.seed)
        todo = [t for t in papers if t["paper_id"] not in done]
    else:
        papers = pick_papers(a.n, held_out_only=a.held_out, seed=seed)
        todo = [p for p in papers.itertuples() if p.doc_id not in done]
    ledger = RAW / f"api_{pre}ledger.json"
    now = balance(prov, key)
    if not ledger.exists():
        ledger.write_text(json.dumps({"start_balance": now}))
    start = json.loads(ledger.read_text())["start_balance"]
    print(f"[api] {mkey}: {len(todo)} to do, {len(done)} done, spent so far {start - now}", flush=True)
    stop, lock, bad = threading.Event(), threading.Lock(), []

    def one(p) -> None:
        if stop.is_set():
            return
        if a.informal:
            msg, tag, temp = p["prompt"], p["tag"], p["temperature"]
            pid, gid, dom = p["paper_id"], p["group_id"], p["domain"]
        else:
            msg, tag, temp = prompt_for(mkey, p)
            pid, gid, dom = p.doc_id, p.group_id, p.domain
        body = {"model": a.model, "messages": [{"role": "user", "content": msg}],
                "max_tokens": a.max_new, **MODEL_OPTS.get(a.model, {})}
        if not a.no_temperature:
            body["temperature"] = temp
        try:
            r = call(f"{base}/chat/completions", key, body)
            text = (r["choices"][0]["message"].get("content") or "").strip()
        except Exception as e:  # noqa: BLE001 - one failed text must not lose the rest
            with lock:
                bad.append(str(e))
                if len(bad) >= 10:
                    stop.set()
            return
        row = {"paper_id": pid, "group_id": gid, "domain": dom,
               "generator": mkey, "prompt_tag": tag,
               "temperature": float("nan") if a.no_temperature else temp, "text": text,
               "model_requested": a.model, "model_returned": r.get("model"), "provider": prov,
               "finish_reason": r["choices"][0].get("finish_reason"), "usage": r.get("usage"),
               "generated_at": datetime.now(timezone.utc).isoformat()}
        with lock:
            rows.append(row)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")

    for i in range(0, len(todo), CHECK_EVERY):
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, todo[i : i + CHECK_EVERY]))
        now = balance(prov, key)
        print(f"[api] {mkey} {len(rows)}/{len(papers)} spent {start - now} errors {len(bad)}",
              flush=True)
        if start - now >= a.cap:
            print("[api] CAP REACHED")
            break
        if stop.is_set():
            break
    if bad:
        print("[api] first errors:", bad[:3])
    if rows:
        d = pd.DataFrame(rows)
        d = d[(d.finish_reason == "stop") & (d.text.str.split().str.len() >= (25 if a.informal else MIN_WORDS))]
        d = d.drop_duplicates("paper_id", keep="last")
        out = RAW / (f"informal_{mkey}.parquet" if a.informal else f"localgen_{mkey}.parquet")
        tmp = out.with_suffix(".tmp")
        d[["paper_id", "group_id", "domain", "generator", "prompt_tag", "temperature",
           "text"]].to_parquet(tmp, index=False)
        tmp.replace(out)
        print(f"[api] kept {len(d)}/{len(rows)} (>= {MIN_WORDS} words); tokens out "
              f"{sum((r['usage'] or {}).get('completion_tokens', 0) for r in rows)}")


if __name__ == "__main__":
    main()
