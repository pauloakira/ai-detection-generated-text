"""GET /models — list registered detectors and their versions."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_service
from app.api.schemas import ModelOut
from app.application.detection_service import DetectionService

router = APIRouter(tags=["detection"])


@router.get("/models", response_model=list[ModelOut])
def list_models(
    service: DetectionService = Depends(get_service),
) -> list[ModelOut]:
    return [
        ModelOut(
            name=m.name, version=m.version, description=m.description, loaded=m.loaded
        )
        for m in service.models()
    ]
