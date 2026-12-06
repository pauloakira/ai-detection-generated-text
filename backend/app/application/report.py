"""Report value objects and the events strategies stream to the API.

Wording rule (docs §5): results are evidence for a human to review — "x% of
passages look AI-written ± margin" — never a verdict on the author.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.document import WindowScore

DISCLAIMER = (
    "These scores are statistical evidence for review, not proof of authorship. "
    "Detectors make mistakes, especially on edited, translated or formulaic text; "
    "read the flagged passages before drawing any conclusion."
)


@dataclass(frozen=True)
class Share:
    """A proportion of windows with an optional 95% interval (None = no sampling error)."""

    estimate: float
    low: float | None = None
    high: float | None = None

    @property
    def margin(self) -> float | None:
        if self.low is None or self.high is None:
            return None
        return (self.high - self.low) / 2


@dataclass(frozen=True)
class ChapterSummary:
    index: int
    title: str
    n_windows: int
    n_not_scorable: int  # not prose; left out of the shares below
    n_scored: int  # windows with a score (all in full scan; sampled in quick mode)
    n_flagged: int  # scored windows in the likely-AI band
    n_uncertain: int  # scored windows in the uncertain band
    # Band shares as observed (never error-corrected): likely AI + uncertain + likely
    # human = 1. Too few passages per chapter for a detector-error correction to mean much.
    ai_share: Share
    uncertain_share: Share
    mean_score: float | None


@dataclass(frozen=True)
class DocumentReport:
    strategy: str  # "full_scan" | "sampled_estimate"
    n_windows: int
    n_not_scorable: int  # not prose (formula/table debris); left out of every share
    n_scored: int  # windows with a final score
    n_expensive: int  # windows the expensive detectors ran on
    # Headline estimate of AI-written passages: Rogan–Gladen-corrected when
    # `correction_applied`, else equal to `ai_share_observed`. Not a band share.
    ai_share: Share
    # Band shares as observed: ai_share_observed + uncertain_share + human_share = 1.
    ai_share_observed: Share
    uncertain_share: Share
    human_share: Share
    chapters: tuple[ChapterSummary, ...]
    flagged: tuple[WindowScore, ...]
    calibration_version: str
    calibrated: bool
    correction: str  # how ai_share was corrected (or why it was not)
    operating_point: dict[str, float]
    tier: str
    detectors: tuple[str, ...]
    stop_reason: str
    elapsed_ms: int
    notes: tuple[str, ...] = ()
    correction_applied: bool = False
    disclaimer: str = DISCLAIMER


# --- streamed events ---------------------------------------------------------------

@dataclass(frozen=True)
class Progress:
    phase: str  # "screening" | "scoring" | "sampling"
    done: int
    total: int


@dataclass(frozen=True)
class WindowResult:
    score: WindowScore


@dataclass(frozen=True)
class EstimateUpdate:
    """Interim Quick-estimate result after each sampled batch."""

    n_sampled: int
    n_windows: int
    ai_share: Share
    batch: int


@dataclass(frozen=True)
class ReportReady:
    report: DocumentReport


Event = Progress | WindowResult | EstimateUpdate | ReportReady
