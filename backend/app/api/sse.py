"""Server-sent-event framing and JSON mapping for document-analysis events.

Wire format (one event per message, JSON payload in `data:`):

  event: document  — {name, n_chars, n_windows, text, chapters[], windows[], dropped{}, mode}
  event: progress  — {phase, done, total}
  event: window    — {index, chapter_index, start, end, score, cheap_score, band,
                      confidence, stage, signals{}}
  event: estimate  — {n_sampled, n_windows, batch, ai_share{estimate, low, high, margin}}
  event: report    — the DocumentReport (see `report_json`)
  event: error     — {code, message}
"""

from __future__ import annotations

import json
from typing import Any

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
from app.domain.document import Band, Document, Window, WindowScore


def frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def share_json(s: Share) -> dict[str, Any]:
    return {"estimate": _r(s.estimate), "low": _r(s.low), "high": _r(s.high),
            "margin": _r(s.margin)}


def window_score_json(ws: WindowScore) -> dict[str, Any]:
    w = ws.window
    scored = ws.band is not Band.NOT_SCORABLE
    return {
        "index": w.index, "chapter_index": w.chapter_index, "start": w.start, "end": w.end,
        "score": ws.score if scored else None,
        "cheap_score": ws.cheap_score if scored else None, "band": ws.band.value,
        "confidence": ws.confidence, "confidence_note": ws.confidence_note if scored else "",
        "stage": ws.stage, "signals": dict(ws.signals),
    }


def document_json(doc: Document, windows: list[Window], mode: str) -> dict[str, Any]:
    return {
        "name": doc.name,
        "mode": mode,
        "n_chars": len(doc.text),
        "n_windows": len(windows),
        "text": doc.text,
        "chapters": [{"index": c.index, "title": c.title, "start": c.start, "end": c.end}
                     for c in doc.chapters],
        "windows": [{"index": w.index, "chapter_index": w.chapter_index, "start": w.start,
                     "end": w.end, "words": w.word_count} for w in windows],
        "dropped": dict(doc.dropped),
    }


def _chapter_json(c: ChapterSummary) -> dict[str, Any]:
    return {"index": c.index, "title": c.title, "n_windows": c.n_windows,
            "n_not_scorable": c.n_not_scorable,
            "n_scored": c.n_scored, "ai_share": share_json(c.ai_share),
            "uncertain_share": share_json(c.uncertain_share), "mean_score": c.mean_score}


def report_json(r: DocumentReport) -> dict[str, Any]:
    return {
        "strategy": r.strategy,
        "n_windows": r.n_windows,
        "n_not_scorable": r.n_not_scorable,
        "not_scorable_share": _r(r.n_not_scorable / r.n_windows if r.n_windows else 0.0),
        "n_scored": r.n_scored,
        "n_expensive": r.n_expensive,
        "ai_share": share_json(r.ai_share),
        "ai_share_observed": share_json(r.ai_share_observed),
        "uncertain_share": share_json(r.uncertain_share),
        "human_share": share_json(r.human_share),
        "chapters": [_chapter_json(c) for c in r.chapters],
        "flagged": [window_score_json(w) for w in r.flagged],
        "calibration_version": r.calibration_version,
        "calibrated": r.calibrated,
        "correction": r.correction,
        "operating_point": r.operating_point,
        "tier": r.tier,
        "detectors": list(r.detectors),
        "stop_reason": r.stop_reason,
        "elapsed_ms": r.elapsed_ms,
        "notes": list(r.notes),
        "disclaimer": r.disclaimer,
    }


def event_frame(ev: Event) -> str:
    match ev:
        case Progress():
            return frame("progress", {"phase": ev.phase, "done": ev.done, "total": ev.total})
        case WindowResult():
            return frame("window", window_score_json(ev.score))
        case EstimateUpdate():
            return frame("estimate", {"n_sampled": ev.n_sampled, "n_windows": ev.n_windows,
                                      "batch": ev.batch, "ai_share": share_json(ev.ai_share)})
        case ReportReady():
            return frame("report", report_json(ev.report))
    raise TypeError(f"unknown event {ev!r}")
