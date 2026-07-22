"""HeuristicDetector — the zero-dependency baseline that ships working today.

It combines two cheap, well-known statistical signals:
  * lexical diversity (type-token ratio) — AI text often repeats vocabulary
  * burstiness (variance of sentence length) — human text is "burstier";
    LLM text tends toward uniform sentence lengths

This is intentionally a weak baseline and an ensemble member, NOT a final
verdict on its own. Stronger detectors (perplexity/Binoculars, fine-tuned
transformer) are added as sibling adapters behind the same `Detector` port.
"""

from __future__ import annotations

from statistics import pvariance

from app.domain.models import ModelInfo, Signal
from app.infrastructure.preprocessing import cleaner

_NAME = "heuristic_baseline"
_VERSION = "0.1.0"


class HeuristicDetector:
    def analyze(self, text: str) -> Signal:
        tokens = cleaner.words(text)
        sents = cleaner.sentences(text)

        if len(tokens) < 20 or len(sents) < 2:
            # Too little signal to judge — abstain toward the midpoint.
            return Signal(detector=_NAME, version=_VERSION, score=0.5, weight=0.5)

        # Lower diversity -> more AI-like. TTR falls with length, so this is a
        # rough proxy only; real calibration comes from trained detectors.
        ttr = len(set(tokens)) / len(tokens)
        diversity_ai = _clamp(1.0 - ttr)

        # Lower sentence-length variance (less bursty) -> more AI-like.
        lengths = [len(cleaner.words(s)) for s in sents]
        mean_len = sum(lengths) / len(lengths)
        burstiness = pvariance(lengths) / (mean_len or 1.0)
        uniform_ai = _clamp(1.0 - min(burstiness / 6.0, 1.0))

        score = 0.5 * diversity_ai + 0.5 * uniform_ai
        return Signal(detector=_NAME, version=_VERSION, score=round(score, 4))

    def info(self) -> ModelInfo:
        return ModelInfo(
            name=_NAME,
            version=_VERSION,
            description="Dependency-free lexical-diversity + burstiness baseline.",
            loaded=True,
        )


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))
