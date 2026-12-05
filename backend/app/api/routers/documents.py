"""POST /documents/analyze — upload a PDF/DOCX/TXT/MD and stream results (SSE).

Multipart form (works from browser dev and from the Tauri webview):
  file           — the document (required)
  mode           — "full" (default; every passage) or "quick" (sampled estimate)
  target_margin  — quick mode: stop when the 95% margin is at most this (default 0.05)
  cascade        — full mode: "true" (default) runs heavy models only where unsure

The 100k-character cap of POST /analyze does not apply here; the upload size cap
(`MAX_UPLOAD_MB`, default 50 MB) does. Bearer-token auth and CORS are applied by
the app-wide middleware, exactly as for the other routes.

Errors before streaming starts are ordinary JSON responses (413/415/422). Once
streaming, a failure is sent as an `error` event and the stream ends.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from app.api.deps import get_document_service
from app.api.sse import document_json, event_frame, frame
from app.application.document_service import MODES, DocumentAnalysisService, EmptyDocument
from app.application.strategies import SamplingOptions
from app.infrastructure.ingestion import SUPPORTED_EXTENSIONS, UnsupportedFormat
from app.infrastructure.settings import get_settings

router = APIRouter(tags=["documents"])
log = logging.getLogger(__name__)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@router.get("/documents/formats")
def formats() -> dict[str, list[str]]:
    return {"extensions": list(SUPPORTED_EXTENSIONS)}


@router.post("/documents/analyze", response_model=None)
async def analyze_document(
    file: UploadFile = File(...),
    mode: str = Form("full"),
    target_margin: float = Form(0.05),
    cascade: bool = Form(True),
    service: DocumentAnalysisService = Depends(get_document_service),
) -> StreamingResponse | JSONResponse:
    if mode not in MODES:
        return _error(422, "bad_mode", f"mode must be one of {', '.join(MODES)}")
    if not 0.005 <= target_margin <= 0.5:
        return _error(422, "bad_margin", "target_margin must be between 0.005 and 0.5")

    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        return _error(413, "too_large", f"File exceeds {limit // (1024 * 1024)} MB")
    if not data:
        return _error(422, "empty_file", "The uploaded file is empty")
    filename = file.filename or "upload.txt"

    try:
        doc, windows = await run_in_threadpool(service.prepare, data, filename)
    except UnsupportedFormat as e:
        return _error(415, "unsupported_format", str(e))
    except EmptyDocument as e:
        return _error(422, "no_prose", str(e))

    sampling = SamplingOptions(target_margin=target_margin)

    def stream() -> Iterator[str]:
        # Sync generator: Starlette iterates it in a worker thread, so model
        # inference never blocks the event loop.
        yield frame("document", document_json(doc, windows, mode))
        try:
            for ev in service.run(doc, windows, mode=mode, sampling=sampling, cascade=cascade):
                yield event_frame(ev)
        except Exception as e:  # noqa: BLE001 — surface to the client, keep the server up
            log.exception("document analysis failed")
            yield frame("error", {"code": "analysis_failed", "message": str(e)})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
