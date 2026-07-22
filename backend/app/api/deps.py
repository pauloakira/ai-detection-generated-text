"""Composition root — wire adapters into the service once, at startup.

This is the ONE place concrete detectors are named. Registering a new detection
method is a one-line change here; nothing else in the API or domain moves.
"""

from __future__ import annotations

from functools import lru_cache

from app.application.detection_service import DetectionService
from app.infrastructure.detectors.heuristic import HeuristicDetector
from app.infrastructure.detectors.naive_bayes import NaiveBayesDetector
from app.infrastructure.models_repo import ModelRepository


@lru_cache(maxsize=1)
def get_service() -> DetectionService:
    repo = ModelRepository()
    detectors = [
        HeuristicDetector(),
        NaiveBayesDetector(artifacts_dir=repo.artifacts_dir),
        # Future adapters (same port):
        #   PerplexityDetector(...)   # Fast-DetectGPT / Binoculars
        #   TransformerDetector(...)  # fine-tuned RoBERTa
    ]
    return DetectionService(detectors=detectors)
