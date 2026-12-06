"""Long-document strategies (docs/research-detection_methods.md §5).

Both are generators of `Event`s so the API can stream them (SSE) as they happen.

* `FullScanStrategy` — every window is scored. The cheap stage screens each
  chunk; expensive detectors run (batched) only where the cheap score is in the
  unsure band (cascade). Results stream in document order.
* `SampledEstimateStrategy` ("Quick estimate") — cheap screen of every window,
  then batches of expensive scoring on a sample stratified by chapter × cheap
  score band (Neyman allocation), a prediction-powered estimate of the AI share
  with finite-population correction, Rogan–Gladen correction for detector error,
  and sequential stopping (interval narrow enough, or Wald SPRT says "all AI" /
  "all human").
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from app.application.report import (
    ChapterSummary,
    DocumentReport,
    EstimateUpdate,
    Event,
    Progress,
    ReportReady,
    Share,
    WindowResult,
)
from app.application.scoring import CheapResult, WindowScorer
from app.domain.document import Band, Document, Window, WindowScore
from app.domain.estimation import (
    Estimate,
    Stratum,
    neyman_allocation,
    residual_variance,
    rogan_gladen_interval,
    sprt,
    stratified_ppi,
)
from app.domain.windowing import is_scorable

MAX_FLAGGED_IN_REPORT = 200


@dataclass(frozen=True)
class RunContext:
    tier: str


def _split(windows: Sequence[Window]) -> tuple[list[Window], list[Window]]:
    """(scorable, not scorable) — the latter are reported but never counted."""
    return ([w for w in windows if is_scorable(w)], [w for w in windows if not is_scorable(w)])


def _skipped_in(skipped: Sequence[Window], chapter: int) -> int:
    return sum(w.chapter_index == chapter for w in skipped)


def _not_scorable_note(n_skipped: int, n_total: int) -> list[str]:
    if not n_skipped:
        return []
    return [f"{n_skipped} of {n_total} passages ({n_skipped / n_total:.0%}) are mostly "
            "formulas, tables or other non-prose: not scorable and left out of all shares."]


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


# Rogan–Gladen is a population correction: it is applied to the document-level
# estimate only, and only with at least this many scored passages. Below that the
# corrected value swings by many points per passage and is not meaningful.
MIN_PASSAGES_FOR_CORRECTION = 30


def _correction(scorer: WindowScorer,
                n_scored: int) -> tuple[float, float, str, dict[str, float]]:
    """(Se, Sp, description, operating point). Se = Sp = 1 means no correction."""
    cal = scorer.calibration
    op = cal.operating_point(0.01)
    info = {"target_fpr": op.target_fpr, "threshold": op.threshold,
            "sensitivity": op.sensitivity, "specificity": op.specificity}
    if not cal.calibrated:
        return 1.0, 1.0, "none — uncalibrated (detector error rates unknown)", info
    if n_scored < MIN_PASSAGES_FOR_CORRECTION:
        return 1.0, 1.0, (f"none — only {n_scored} passages scored; the correction for "
                          f"detector error needs at least {MIN_PASSAGES_FOR_CORRECTION}"), info
    text = (f"Rogan–Gladen with sensitivity {op.sensitivity:.2f} and specificity "
            f"{op.specificity:.2f} at {op.target_fpr:.0%} FPR, on the whole-document "
            "estimate only")
    return op.sensitivity, op.specificity, text, info


def _notes(scorer: WindowScorer, ctx: RunContext) -> list[str]:
    notes = ["Shares are of ~400-word passages (windows overlap by ~50 words), not of words."]
    if not scorer.calibration.calibrated:
        notes.append("Uncalibrated: thresholds are defaults, not fitted to a target "
                     "false-positive rate. Treat scores as relative, not absolute.")
    if scorer.calibration.error:
        notes.append(f"Calibration file rejected: {scorer.calibration.error}")
    if ctx.tier == "lite":
        notes.append("Lite tier: only the lightweight heuristic ran (heavy models not "
                     "loaded or not installed). Its scores are weak evidence.")
    return notes


def _flagged(scores: Sequence[WindowScore]) -> tuple[WindowScore, ...]:
    flagged = sorted((s for s in scores if s.flagged), key=lambda s: -s.score)
    return tuple(sorted(flagged[:MAX_FLAGGED_IN_REPORT], key=lambda s: s.window.index))


# --- Full scan ---------------------------------------------------------------------

class FullScanStrategy:
    name = "full_scan"

    def __init__(self, scorer: WindowScorer, ctx: RunContext, cascade: bool = True) -> None:
        self.scorer = scorer
        self.ctx = ctx
        self.cascade = cascade

    def run(self, doc: Document, windows: Sequence[Window]) -> Iterator[Event]:
        started = time.perf_counter()
        scorer = self.scorer
        windows, skipped = _split(windows)
        for w in skipped:
            yield WindowResult(scorer.not_scorable(w))
        n = len(windows)
        results: list[WindowScore] = []
        n_expensive = 0
        chunk = scorer.batch_size  # one inference batch per streamed update
        yield Progress("scoring", 0, n)
        for i in range(0, n, chunk):
            part = windows[i:i + chunk]
            cheap = scorer.screen(part)
            todo = [j for j, c in enumerate(cheap)
                    if scorer.has_expensive and (not self.cascade or scorer.unsure(c))]
            exp = dict(zip(todo, scorer.score_expensive([part[j] for j in todo]), strict=True))
            n_expensive += sum(1 for v in exp.values() if v)
            for j, w in enumerate(part):
                ws = scorer.finalize(w, cheap[j], exp.get(j))
                results.append(ws)
                yield WindowResult(ws)
            yield Progress("scoring", len(results), n)
        yield ReportReady(self._report(doc, results, skipped, n_expensive, started))

    def _report(self, doc: Document, results: list[WindowScore], skipped: list[Window],
                n_expensive: int, started: float) -> DocumentReport:
        se, sp, correction, op = _correction(self.scorer, len(results))
        n = len(results) or 1
        flagged = sum(r.flagged for r in results)
        unc = sum(r.band is Band.UNCERTAIN for r in results)
        observed = flagged / n
        corrected = _rg(observed, se, sp)
        chapters = []
        by_ch: dict[int, list[WindowScore]] = defaultdict(list)
        for r in results:
            by_ch[r.window.chapter_index].append(r)
        for ch in doc.chapters:
            rs = by_ch.get(ch.index, [])
            out = _skipped_in(skipped, ch.index)
            if not rs and not out:
                continue
            k = len(rs) or 1
            c_flag = sum(r.flagged for r in rs)
            c_unc = sum(r.band is Band.UNCERTAIN for r in rs)
            chapters.append(ChapterSummary(
                index=ch.index, title=ch.title, n_windows=len(rs) + out,
                n_not_scorable=out, n_scored=len(rs), n_flagged=c_flag, n_uncertain=c_unc,
                ai_share=Share(c_flag / k),
                uncertain_share=Share(c_unc / k),
                mean_score=round(sum(r.score for r in rs) / k, 4) if rs else None,
            ))
        notes = _notes(self.scorer, self.ctx)
        notes += _not_scorable_note(len(skipped), len(results) + len(skipped))
        if self.cascade and self.scorer.has_expensive \
                and self.scorer.calibration.cascade_enabled:
            notes.append(f"Cascade: the full detector set ran on {n_expensive} of "
                         f"{len(results)} passages where the quick screen was unsure.")
        return DocumentReport(
            strategy=self.name,
            n_windows=len(results) + len(skipped),
            n_not_scorable=len(skipped),
            n_scored=len(results),
            n_expensive=n_expensive,
            ai_share=Share(corrected),
            ai_share_observed=Share(observed),
            uncertain_share=Share(unc / n),
            human_share=Share((len(results) - flagged - unc) / n),
            correction_applied=(se, sp) != (1.0, 1.0),
            chapters=tuple(chapters),
            flagged=_flagged(results),
            calibration_version=self.scorer.calibration.label,
            calibrated=self.scorer.calibration.calibrated,
            correction=correction,
            operating_point=op,
            tier=self.ctx.tier,
            detectors=tuple(self.scorer.detector_names),
            stop_reason="complete",
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            notes=tuple(notes),
        )


def _rg(p: float, se: float, sp: float) -> float:
    return _clip((p + sp - 1) / (se + sp - 1))


# --- Sampled estimate ----------------------------------------------------------------

@dataclass(frozen=True)
class SamplingOptions:
    target_margin: float = 0.05  # stop when the 95% half-width (corrected) is ≤ this
    batch_size: int = 16
    min_samples: int = 20
    max_fraction: float = 1.0  # cap on the sampled share of windows
    bands: int = 3  # cheap-score bands per chapter (tertiles)
    # Wald SPRTs on the flag rate p: "all human" (p = 1 − sprt_p_all) against
    # "some AI" (p = sprt_p_some), and "all AI" (p = sprt_p_all) against
    # "some human" (p = 1 − sprt_p_some).
    sprt_p_some: float = 0.2
    sprt_p_all: float = 0.98
    sprt_alpha: float = 0.01
    seed: int = 0


class SampledEstimateStrategy:
    name = "sampled_estimate"

    def __init__(self, scorer: WindowScorer, ctx: RunContext,
                 options: SamplingOptions | None = None) -> None:
        self.scorer = scorer
        self.ctx = ctx
        self.opt = options or SamplingOptions()

    def run(self, doc: Document, windows: Sequence[Window]) -> Iterator[Event]:
        started = time.perf_counter()
        scorer, opt = self.scorer, self.opt
        windows, skipped = _split(windows)
        for w in skipped:
            yield WindowResult(scorer.not_scorable(w))
        n = len(windows)
        rng = random.Random(opt.seed)

        # Phase 1 — cheap screen of every window (predictions f).
        cheap: list[CheapResult] = []
        step = max(32, n // 20 or 1)
        yield Progress("screening", 0, n)
        for i in range(0, n, step):
            cheap.extend(scorer.screen(windows[i:i + step]))
            yield Progress("screening", len(cheap), n)
        f = [c.score for c in cheap]

        # Strata: chapter × cheap-score band (tertiles over the document).
        cuts = _quantile_cuts(f, opt.bands)
        strata_idx: dict[tuple[int, int], list[int]] = defaultdict(list)
        for i, w in enumerate(windows):
            strata_idx[(w.chapter_index, _band_of(f[i], cuts))].append(i)
        keys = sorted(strata_idx)
        for k in keys:
            rng.shuffle(strata_idx[k])  # sampling order within each stratum

        sampled: dict[int, WindowScore] = {}
        taken = {k: 0 for k in keys}
        max_n = min(n, max(1, math.ceil(opt.max_fraction * n)))
        # The stopping rule always uses the corrected margin (wider, so stricter); what is
        # shown follows the report's rule (corrected only from MIN_PASSAGES_FOR_CORRECTION).
        se, sp, _, _ = _correction(scorer, n_scored=max(n, MIN_PASSAGES_FOR_CORRECTION))
        stop_reason = "exhausted"
        batch_no = 0

        while len(sampled) < max_n:
            batch_no += 1
            if batch_no == 1:
                # Seed every stratum once (its variance is shrunk toward 0.25 until
                # more samples arrive), then fill the batch by Neyman allocation.
                add = [min(1, len(strata_idx[k])) for k in keys]
                extra = max(0, opt.batch_size - sum(add))
                more = neyman_allocation([len(strata_idx[k]) for k in keys], add,
                                         self._spreads(keys, strata_idx, taken, sampled, f),
                                         extra)
                add = [a + m for a, m in zip(add, more, strict=True)]
            else:
                add = neyman_allocation([len(strata_idx[k]) for k in keys],
                                        [taken[k] for k in keys],
                                        self._spreads(keys, strata_idx, taken, sampled, f),
                                        opt.batch_size)
            budget = max_n - len(sampled)
            picks: list[int] = []
            for k, a in zip(keys, add, strict=True):
                for _ in range(a):
                    if len(picks) >= budget:
                        break
                    picks.append(strata_idx[k][taken[k]])
                    taken[k] += 1
            if not picks:
                break
            # Score in random order: the SPRT below reads flags in this order, and a
            # document-ordered sequence (chapter by chapter) would bias it.
            rng.shuffle(picks)
            # Stream each inference batch as soon as it is scored.
            for j in range(0, len(picks), scorer.batch_size):
                part = picks[j:j + scorer.batch_size]
                exp = scorer.score_expensive([windows[i] for i in part]) \
                    if scorer.has_expensive else [()] * len(part)
                for i, e in zip(part, exp, strict=True):
                    ws = scorer.finalize(windows[i], cheap[i], e or None)
                    sampled[i] = ws
                    yield WindowResult(ws)
                yield Progress("sampling", len(sampled), n)

            raw_est = self._estimate(keys, strata_idx, taken, sampled, f)
            est = rogan_gladen_interval(raw_est, se, sp)
            shown = est if len(sampled) >= MIN_PASSAGES_FOR_CORRECTION else raw_est
            yield EstimateUpdate(len(sampled), n,
                                 Share(shown.estimate, shown.low, shown.high), batch_no)
            if len(sampled) >= n:
                stop_reason = "exhausted"
                break
            if len(sampled) >= opt.min_samples:
                if est.margin <= opt.target_margin:
                    stop_reason = "target_margin"
                    break
                flags = [ws.flagged for ws in sampled.values()]  # random sampling order
                if sprt(flags, 1 - opt.sprt_p_some, opt.sprt_p_all, opt.sprt_alpha,
                        opt.sprt_alpha) == "h1":
                    stop_reason = "sprt_all_ai"
                    break
                if sprt(flags, opt.sprt_p_some, 1 - opt.sprt_p_all, opt.sprt_alpha,
                        opt.sprt_alpha) == "h1":
                    stop_reason = "sprt_all_human"
                    break
            if len(sampled) >= max_n:
                stop_reason = "max_fraction"
                break

        yield ReportReady(self._report(doc, windows, skipped, keys, strata_idx, taken, sampled, f,
                                       stop_reason, started))

    # --- helpers --------------------------------------------------------------
    @staticmethod
    def _strata(keys, strata_idx, taken, sampled, f, label) -> list[Stratum]:
        out = []
        for k in keys:
            idx = strata_idx[k]
            done = [i for i in idx[:taken[k]] if i in sampled]
            preds = tuple(f[i] for i in idx) if label == "ai" else tuple(0.0 for _ in idx)
            y = tuple(
                float(sampled[i].flagged if label == "ai" else sampled[i].band is Band.UNCERTAIN)
                for i in done
            )
            fs = tuple(f[i] if label == "ai" else 0.0 for i in done)
            out.append(Stratum(key=k, predictions=preds, sampled_y=y, sampled_f=fs))
        return out

    def _estimate(self, keys, strata_idx, taken, sampled, f, label: str = "ai") -> Estimate:
        return stratified_ppi(self._strata(keys, strata_idx, taken, sampled, f, label))

    def _spreads(self, keys, strata_idx, taken, sampled, f) -> list[float]:
        out = []
        for s in self._strata(keys, strata_idx, taken, sampled, f, "ai"):
            r = [y - p for y, p in zip(s.sampled_y, s.sampled_f, strict=True)]
            out.append(math.sqrt(residual_variance(r)))
        return out

    def _report(self, doc, windows, skipped, keys, strata_idx, taken, sampled, f, stop_reason,
                started) -> DocumentReport:
        scorer = self.scorer
        se, sp, correction, op = _correction(scorer, len(sampled))
        raw = self._estimate(keys, strata_idx, taken, sampled, f, "ai")
        corrected = rogan_gladen_interval(raw, se, sp)
        unc = self._estimate(keys, strata_idx, taken, sampled, f, "unc")
        chapters = []
        for ch in doc.chapters:
            ck = [k for k in keys if k[0] == ch.index]
            out = _skipped_in(skipped, ch.index)
            if not ck and not out:
                continue
            c_raw = self._estimate(ck, strata_idx, taken, sampled, f, "ai")
            c_unc = self._estimate(ck, strata_idx, taken, sampled, f, "unc")
            idx = [i for k in ck for i in strata_idx[k]]
            done = [sampled[i] for i in idx if i in sampled]
            chapters.append(ChapterSummary(
                index=ch.index, title=ch.title, n_windows=len(idx) + out,
                n_not_scorable=out, n_scored=len(done),
                n_flagged=sum(w.flagged for w in done),
                n_uncertain=sum(w.band is Band.UNCERTAIN for w in done),
                ai_share=Share(c_raw.estimate, c_raw.low, c_raw.high),
                uncertain_share=Share(c_unc.estimate, c_unc.low, c_unc.high),
                mean_score=round(sum(s.score for s in done) / len(done), 4) if done else None,
            ))
        results = [sampled[i] for i in sorted(sampled)]
        notes = _notes(scorer, self.ctx)
        n = len(windows)
        notes.insert(0, f"Quick estimate: {len(results)} of {n} passages "
                        f"({len(results) / max(n, 1):.0%}) were sampled and fully scored; "
                        "the rest were only screened. Only sampled passages are "
                        "highlighted, and the share is an estimate with a margin.")
        notes += _not_scorable_note(len(skipped), n + len(skipped))
        if stop_reason.startswith("sprt"):
            which = "flagged" if stop_reason == "sprt_all_ai" else "unflagged"
            notes.append("Stopped early: a sequential test found the sampled passages "
                         f"consistently {which}.")
        human = _clip(1 - raw.estimate - unc.estimate)
        return DocumentReport(
            strategy=self.name,
            n_windows=n + len(skipped),
            n_not_scorable=len(skipped),
            n_scored=len(results),
            n_expensive=sum(1 for r in results if r.stage == "full"),
            ai_share=Share(corrected.estimate, corrected.low, corrected.high),
            ai_share_observed=Share(raw.estimate, raw.low, raw.high),
            uncertain_share=Share(unc.estimate, unc.low, unc.high),
            human_share=Share(human),
            correction_applied=(se, sp) != (1.0, 1.0),
            chapters=tuple(chapters),
            flagged=_flagged(results),
            calibration_version=scorer.calibration.label,
            calibrated=scorer.calibration.calibrated,
            correction=correction,
            operating_point=op,
            tier=self.ctx.tier,
            detectors=tuple(scorer.detector_names),
            stop_reason=stop_reason,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            notes=tuple(notes),
        )


def _quantile_cuts(values: Sequence[float], bands: int) -> list[float]:
    if bands <= 1 or len(values) < bands * 3:
        return []
    s = sorted(values)
    cuts = [s[int(len(s) * b / bands)] for b in range(1, bands)]
    return sorted(set(cuts))


def _band_of(x: float, cuts: Sequence[float]) -> int:
    return sum(x >= c for c in cuts)
