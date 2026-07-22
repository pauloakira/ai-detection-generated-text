"""POST /analyze — the hot path. Text in the body, verdict + signals out."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_service
from app.api.schemas import AnalyzeRequest, VerdictOut
from app.application.detection_service import DetectionService

router = APIRouter(tags=["detection"])


@router.post("/analyze", response_model=VerdictOut)
def analyze(
    request: AnalyzeRequest,
    service: DetectionService = Depends(get_service),
) -> VerdictOut:
    result = service.analyze(request.text)
    return VerdictOut.from_domain(result)
