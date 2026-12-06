from dataclasses import replace

import pytest

from app.application.report import EstimateUpdate, Progress, ReportReady, WindowResult
from app.application.scoring import WindowScorer
from app.application.strategies import (
    FullScanStrategy,
    RunContext,
    SampledEstimateStrategy,
    SamplingOptions,
)
from app.domain.calibration import Calibration, OperatingPoint
from app.domain.document import WindowConfig
from app.domain.windowing import make_windows
from tests.fakes import FakeCheap, FakeExpensive, make_doc

CFG = WindowConfig(words=20, overlap=0, min_words=5)
CTX = RunContext(tier="standard")


def _windows(doc):
    return make_windows(doc, CFG)


def _split(events):
    windows = [e.score for e in events if isinstance(e, WindowResult)]
    reports = [e.report for e in events if isinstance(e, ReportReady)]
    estimates = [e for e in events if isinstance(e, EstimateUpdate)]
    return windows, reports, estimates


def calibrated(se: float = 0.8, sp: float = 0.9) -> Calibration:
    return Calibration(
        version="test-1", calibrated=True,
        operating_points=(OperatingPoint(0.01, 0.6, se, sp), OperatingPoint(0.05, 0.4, 0.9, 0.8)),
    )


# --- full scan -----------------------------------------------------------------

def test_full_scan_streams_every_window_in_order_and_reports_shares() -> None:
    doc = make_doc([(6, 2), (2, 6)])  # 8 AI windows of 16
    ws = _windows(doc)
    assert len(ws) == 16
    exp = FakeExpensive()
    scorer = WindowScorer([FakeCheap()], [exp], Calibration.default(), batch_size=4)
    events = list(FullScanStrategy(scorer, CTX).run(doc, ws))
    windows, (report,), _ = _split(events)
    assert [w.window.index for w in windows] == list(range(16))
    assert isinstance(events[0], Progress) and isinstance(events[-1], ReportReady)
    assert report.ai_share.estimate == pytest.approx(0.5)
    assert report.ai_share.margin is None  # census: no sampling error
    assert report.calibration_version == "uncalibrated"
    assert [c.ai_share.estimate for c in report.chapters] == [0.25, 0.75]
    assert len(report.flagged) == 8
    assert max(exp.batches) <= 4  # batched
    assert report.n_expensive == 16


def test_cascade_skips_expensive_detectors_where_the_screen_is_confident() -> None:
    doc = make_doc([(4, 4)])
    ws = _windows(doc)
    exp = FakeExpensive()
    # Screen is confident on human windows (0.05), unsure on AI ones (0.5).
    cal = Calibration(version="t", calibrated=True, cascade_low=0.25, cascade_high=0.75,
                      operating_points=(OperatingPoint(0.01, 0.6, 0.9, 0.95),))
    scorer = WindowScorer([FakeCheap(score_for_ai=0.5, score_for_human=0.05)], [exp],
                          cal, batch_size=8)
    windows, (report,), _ = _split(list(FullScanStrategy(scorer, CTX).run(doc, ws)))
    assert exp.seen == 4
    assert report.n_expensive == 4
    stages = {w.window.index: w.stage for w in windows}
    assert sorted(stages.values()).count("cheap") == 4
    assert report.ai_share_observed.estimate == pytest.approx(0.5)


def test_uncalibrated_cascade_runs_expensive_detectors_everywhere() -> None:
    doc = make_doc([(4, 4)])
    exp = FakeExpensive()
    scorer = WindowScorer([FakeCheap(score_for_ai=0.5, score_for_human=0.01)], [exp],
                          Calibration.default())
    list(FullScanStrategy(scorer, CTX).run(doc, _windows(doc)))
    assert exp.seen == 8  # the uncalibrated screen is never trusted to skip


def test_full_scan_applies_rogan_gladen_when_calibrated() -> None:
    doc = make_doc([(32, 8)])  # ≥ MIN_PASSAGES_FOR_CORRECTION
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], calibrated(0.8, 0.9))
    _, (report,), _ = _split(list(FullScanStrategy(scorer, CTX).run(doc, _windows(doc))))
    assert report.ai_share_observed.estimate == pytest.approx(0.2)
    # (0.2 + 0.9 − 1)/(0.8 + 0.9 − 1) = 0.1/0.7
    assert report.ai_share.estimate == pytest.approx(0.1 / 0.7)
    assert "Rogan" in report.correction and report.correction_applied


def test_lite_tier_full_scan_uses_the_screen_only() -> None:
    doc = make_doc([(3, 1)])
    scorer = WindowScorer([FakeCheap(0.9, 0.1)], [], Calibration.default())
    windows, (report,), _ = _split(list(
        FullScanStrategy(scorer, RunContext(tier="lite")).run(doc, _windows(doc))))
    assert all(w.stage == "cheap" for w in windows)
    assert report.ai_share.estimate == pytest.approx(0.25)
    assert any("Lite tier" in n for n in report.notes)


# --- sampled estimate --------------------------------------------------------------

def test_quick_estimate_census_equals_full_scan() -> None:
    doc = make_doc([(10, 5), (3, 12)])  # 17 / 30 AI
    ws = _windows(doc)
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], Calibration.default())
    opt = SamplingOptions(target_margin=0.0001, batch_size=7, min_samples=5)
    windows, (report,), estimates = _split(list(
        SampledEstimateStrategy(scorer, CTX, opt).run(doc, ws)))
    assert len(windows) == 30 and len({w.window.index for w in windows}) == 30
    assert report.stop_reason == "exhausted"
    assert report.ai_share.estimate == pytest.approx(17 / 30)
    assert report.ai_share.margin == pytest.approx(0.0)  # FPC: census has no error
    assert [e.n_sampled for e in estimates] == sorted(e.n_sampled for e in estimates)
    chapters = {c.index: c for c in report.chapters}
    assert chapters[0].ai_share.estimate == pytest.approx(5 / 15)
    assert chapters[1].ai_share.estimate == pytest.approx(12 / 15)


def test_quick_estimate_stops_early() -> None:
    doc = make_doc([(60, 20), (30, 50), (70, 10)])  # 80 / 240 AI = 1/3
    ws = _windows(doc)
    exp = FakeExpensive()
    scorer = WindowScorer([FakeCheap()], [exp], Calibration.default(), batch_size=8)
    opt = SamplingOptions(target_margin=0.10, batch_size=16, seed=3)
    windows, (report,), estimates = _split(list(
        SampledEstimateStrategy(scorer, CTX, opt).run(doc, ws)))
    assert report.stop_reason == "target_margin"
    assert report.n_scored < 240 and exp.seen == report.n_scored
    assert report.ai_share.margin <= 0.10 + 1e-9
    # Every chapter got sampled (stratification) and has its own estimate.
    assert all(c.n_scored >= 2 for c in report.chapters)
    assert len(estimates) >= 2


def test_quick_estimate_interval_coverage_over_many_runs() -> None:
    """Nominal 95%; sequential stopping costs some. Other scenarios measured 88–96%."""
    doc = make_doc([(60, 20), (30, 50), (70, 10)])  # truth 1/3
    ws = _windows(doc)
    hits = 0
    runs = 200
    for seed in range(runs):
        scorer = WindowScorer([FakeCheap()], [FakeExpensive()], Calibration.default())
        opt = SamplingOptions(target_margin=0.10, batch_size=16, seed=seed)
        *_, last = SampledEstimateStrategy(scorer, CTX, opt).run(doc, ws)
        r = last.report.ai_share
        hits += r.low <= 1 / 3 <= r.high
    assert hits / runs >= 0.92


def test_quick_estimate_rogan_gladen_on_the_estimate() -> None:
    doc = make_doc([(20, 20)])
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], calibrated(0.8, 0.9))
    opt = SamplingOptions(target_margin=0.0001, min_samples=1)
    _, (report,), _ = _split(list(SampledEstimateStrategy(scorer, CTX, opt).run(
        doc, _windows(doc))))
    assert report.ai_share_observed.estimate == pytest.approx(0.5)
    assert report.ai_share.estimate == pytest.approx((0.5 + 0.9 - 1) / 0.7)


def test_quick_estimate_sprt_stops_on_an_all_ai_document() -> None:
    doc = make_doc([(0, 150), (0, 150)])
    exp = FakeExpensive()
    scorer = WindowScorer([FakeCheap()], [exp], Calibration.default())
    opt = SamplingOptions(target_margin=0.001, batch_size=8, min_samples=20)
    _, (report,), _ = _split(list(SampledEstimateStrategy(scorer, CTX, opt).run(
        doc, _windows(doc))))
    assert report.stop_reason in ("sprt_all_ai", "target_margin")
    assert report.n_scored <= 40
    assert report.ai_share.estimate == pytest.approx(1.0)


def test_quick_estimate_uses_the_screen_to_reduce_variance() -> None:
    """A screen that tracks the truth (PPI) gives a narrower interval than one
    that carries no information, for the same sample size."""
    doc = make_doc([(40, 40), (40, 40)])
    ws = _windows(doc)
    opt = SamplingOptions(target_margin=0.0001, max_fraction=0.3, seed=1)

    def margin(cheap) -> float:
        scorer = WindowScorer([cheap], [FakeExpensive()], Calibration.default())
        *_, last = SampledEstimateStrategy(scorer, CTX, opt).run(doc, ws)
        return last.report.ai_share.margin

    informative = margin(FakeCheap(score_for_ai=0.9, score_for_human=0.1))
    useless = margin(FakeCheap(score_for_ai=0.5, score_for_human=0.5))
    assert informative < useless


# --- not scorable --------------------------------------------------------------------

def _with_debris(n_prose: int, n_debris: int):
    from dataclasses import replace as rep

    ws = _windows(make_doc([(n_prose, n_debris)]))
    return [rep(w, text="x = 1 + 2 ( a , b ) zzai") if i >= n_prose else w
            for i, w in enumerate(ws)]


def test_not_scorable_windows_are_reported_and_left_out_of_shares() -> None:
    doc = make_doc([(6, 2)])
    for strategy in (
        FullScanStrategy(WindowScorer([FakeCheap()], [FakeExpensive()], Calibration.default()),
                         CTX),
        SampledEstimateStrategy(
            WindowScorer([FakeCheap()], [FakeExpensive()], Calibration.default()), CTX,
            SamplingOptions(target_margin=0.0001)),
    ):
        windows, (r,), _ = _split(list(strategy.run(doc, _with_debris(6, 2))))
        assert [w.band.value for w in windows].count("not_scorable") == 2
        assert (r.n_windows, r.n_not_scorable, r.n_scored) == (8, 2, 6)
        assert r.ai_share.estimate == pytest.approx(0.0)  # debris contains the AI marker
        assert r.chapters[0].n_not_scorable == 2
        assert any("not scorable" in n for n in r.notes)


def test_a_document_with_no_scorable_window_still_reports() -> None:
    doc = make_doc([(0, 3)])
    for cls in (FullScanStrategy, SampledEstimateStrategy):
        s = cls(WindowScorer([FakeCheap()], [FakeExpensive()], Calibration.default()), CTX)
        _, (r,), _ = _split(list(s.run(doc, _with_debris(0, 3))))
        assert (r.n_not_scorable, r.n_scored) == (3, 0)


def test_cascade_band_applies_to_its_own_detector_and_decides_the_band() -> None:
    cal = Calibration(version="t", calibrated=True, cascade_low=0.2, cascade_high=0.9,
                      cascade_detector="fake_cheap",
                      operating_points=(OperatingPoint(0.01, 0.95, 0.9, 0.99),
                                        OperatingPoint(0.05, 0.1, 0.9, 0.95)))
    doc = make_doc([(3, 3)])
    exp = FakeExpensive()
    scorer = WindowScorer([FakeCheap(0.92, 0.15)], [exp], cal)
    windows, _, _ = _split(list(FullScanStrategy(scorer, CTX).run(doc, _windows(doc))))
    assert exp.seen == 0
    assert [w.band.value for w in windows] == ["likely_human"] * 3 + ["likely_ai"] * 3
    missing = Calibration(version="t", calibrated=True, cascade_low=0.2, cascade_high=0.9,
                          cascade_detector="absent", operating_points=cal.operating_points)
    list(FullScanStrategy(WindowScorer([FakeCheap(0.92, 0.15)], [exp], missing), CTX)
         .run(doc, _windows(doc)))
    assert exp.seen == 6  # its screen did not run, so nothing may be skipped


# --- shares add up; correction only where meaningful --------------------------------

def _check_partition(report) -> None:
    total = (report.ai_share_observed.estimate + report.uncertain_share.estimate
             + report.human_share.estimate)
    assert total == pytest.approx(1.0)
    for c in report.chapters:
        assert c.ai_share.estimate + c.uncertain_share.estimate <= 1.0 + 1e-9
        if c.n_scored:
            assert c.ai_share.estimate == pytest.approx(c.n_flagged / c.n_scored)
            assert c.uncertain_share.estimate == pytest.approx(c.n_uncertain / c.n_scored)


def test_small_chapter_shares_are_raw_and_never_exceed_100_percent() -> None:
    """The reported bug: a 4-passage chapter, 3 flagged + 1 uncertain, showed
    likely AI 92% (corrected) next to uncertain 25% (raw)."""
    doc = make_doc([(1, 3), (30, 6)])
    ws = _windows(doc)
    unsure_text = next(w.text for w in ws if w.chapter_index == 0 and "zzai" not in w.text)

    class OneUnsure(FakeExpensive):
        def analyze_batch(self, texts):
            out = super().analyze_batch(texts)
            return [replace(sg, score=0.5) if t == unsure_text else sg
                    for t, sg in zip(texts, out, strict=True)]

    scorer = WindowScorer([FakeCheap()], [OneUnsure()], calibrated(0.82, 0.99))
    _, (report,), _ = _split(list(FullScanStrategy(scorer, CTX).run(doc, ws)))
    intro = report.chapters[0]
    assert (intro.n_scored, intro.n_flagged, intro.n_uncertain) == (4, 3, 1)
    assert intro.ai_share.estimate == pytest.approx(0.75)  # raw, not 0.91
    assert intro.uncertain_share.estimate == pytest.approx(0.25)
    _check_partition(report)
    # 40 scored passages: the whole-document headline estimate is corrected.
    assert report.correction_applied
    assert report.ai_share_observed.estimate == pytest.approx(9 / 40)
    assert report.ai_share.estimate == pytest.approx((9 / 40 + 0.99 - 1) / (0.82 + 0.99 - 1))


def test_correction_needs_enough_passages() -> None:
    doc = make_doc([(1, 3)])  # 4 passages: a corrected share would be meaningless
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], calibrated(0.82, 0.99))
    _, (report,), _ = _split(list(FullScanStrategy(scorer, CTX).run(doc, _windows(doc))))
    assert not report.correction_applied
    assert report.ai_share.estimate == report.ai_share_observed.estimate == pytest.approx(0.75)
    assert "at least 30" in report.correction
    _check_partition(report)


def test_quick_estimate_chapters_are_raw_and_shares_partition() -> None:
    doc = make_doc([(2, 3), (30, 10)])
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], calibrated(0.82, 0.99))
    opt = SamplingOptions(target_margin=0.0001, min_samples=5)
    _, (report,), _ = _split(list(SampledEstimateStrategy(scorer, CTX, opt).run(
        doc, _windows(doc))))
    assert report.correction_applied  # 45 sampled
    assert report.chapters[0].ai_share.estimate == pytest.approx(3 / 5)
    _check_partition(report)


def test_flagged_passage_with_disagreeing_detectors_explains_its_confidence() -> None:
    """The reported case: score 99% shown as "low confidence" with no reason."""
    from app.api.sse import window_score_json
    from app.domain.calibration import confidence_for, confidence_reason

    signals = [("modernbert", 0.99), ("lm_features_gpt2", 0.35),
               ("classical_tfidf", 0.78), ("heuristic_baseline", 0.26)]
    threshold = 0.92  # a calibrated 1%-FPR threshold sits high
    assert confidence_for(0.99, threshold, [v for _, v in signals]) == "low"  # unchanged
    note = confidence_reason(0.99, threshold, signals)
    assert "detectors disagree" in note
    assert "modernbert 99%, classical_tfidf 78% lean AI" in note
    assert "lm_features_gpt2 35%, heuristic_baseline 26% lean human" in note
    assert "within 12 points of the flag threshold (92%)" in note

    # Through the scorer and onto the wire.
    doc = make_doc([(0, 1)])
    w = _windows(doc)[0]
    scorer = WindowScorer([FakeCheap()], [FakeExpensive()], calibrated())
    ws = scorer.finalize(w, scorer.screen([w])[0], scorer.score_expensive([w])[0])
    assert ws.flagged and ws.confidence_note
    assert window_score_json(ws)["confidence_note"] == ws.confidence_note


def test_confident_passage_says_why() -> None:
    from app.domain.calibration import confidence_reason

    assert "far from the flag threshold and the detectors agree" in confidence_reason(
        0.95, 0.6, [("a", 0.9), ("b", 0.95)])
    assert "differ widely" in confidence_reason(0.95, 0.6, [("a", 0.55), ("b", 0.99)])
