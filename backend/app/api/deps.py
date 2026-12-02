"""Composition root — wire adapters into services once, at startup.

This is the ONE place concrete detectors and infrastructure are named.
"""

from __future__ import annotations

from functools import lru_cache

from app.application.detection_service import DetectionService
from app.application.document_service import DocumentAnalysisService
from app.infrastructure.detectors.registry import DetectorRegistry
from app.infrastructure.ingestion import DocumentExtractor
from app.infrastructure.settings import Settings, get_settings


@lru_cache(maxsize=1)
def get_registry() -> DetectorRegistry:
    return DetectorRegistry(get_settings())


@lru_cache(maxsize=1)
def get_service() -> DetectionService:
    registry = get_registry()
    # A provider, not a list: heavy models join the ensemble once they finish loading.
    return DetectionService(detectors=registry.all_detectors)


@lru_cache(maxsize=1)
def get_document_service() -> DocumentAnalysisService:
    registry = get_registry()
    return DocumentAnalysisService(
        extractor=DocumentExtractor(),
        provider=registry,
        batch_size=registry.settings.inference_batch,
    )


def settings() -> Settings:
    return get_settings()
