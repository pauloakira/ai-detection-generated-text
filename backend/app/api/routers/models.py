"""GET /models — detectors with readiness; GET /models/status — tier summary."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.api.schemas import CalibrationOut, ModelOut, SystemStatusOut
from app.infrastructure.detectors.registry import DetectorRegistry

router = APIRouter(tags=["detection"])


def _models(registry: DetectorRegistry) -> list[ModelOut]:
    return [
        ModelOut(name=m.name, version=m.version, description=m.description, loaded=m.loaded,
                 status=m.status, cost=m.cost, detail=m.detail)
        for m in registry.models()
    ]


@router.get("/models", response_model=list[ModelOut])
def list_models(registry: DetectorRegistry = Depends(get_registry)) -> list[ModelOut]:
    return _models(registry)


@router.get("/models/status", response_model=SystemStatusOut)
def models_status(registry: DetectorRegistry = Depends(get_registry)) -> SystemStatusOut:
    cal = registry.calibration()
    return SystemStatusOut(
        tier=registry.tier(),
        loading=registry.loading(),
        models_dir=str(registry.repo.models_dir),
        models_dir_available=registry.repo.available,
        device=registry.settings.device,
        calibration=CalibrationOut(version=cal.label, calibrated=cal.calibrated,
                                   error=cal.error),
        models=_models(registry),
    )
