"""ASGI entry point for the inference sidecar.

Run standalone in dev:
    uvicorn app.main:app --host 127.0.0.1 --port 8756

Packaged, the Rust shell launches this bound to 127.0.0.1 on a random free port
and injects APP_TOKEN; the middleware then rejects any request without it, so no
other local process can reach the model.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import get_registry
from app.api.routers import analyze, documents, health, models

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Heavy models load in a background thread: the API answers immediately on
    # the Lite tier and upgrades to Standard as each model becomes ready.
    get_registry().start_background_load()
    yield


app = FastAPI(
    title="AI Text Detector — inference sidecar",
    version="0.2.0",
    docs_url="/docs",
    lifespan=lifespan,
)

# CORS is only needed for browser-based dev (Vite at :1420 → sidecar). In the
# packaged Tauri app the webview calls the sidecar from the app origin, and the
# per-launch bearer token is the real access gate. Origins come from
# CORS_ORIGINS (comma-separated) or default to the local dev ports.
_default_origins = "http://localhost:1420,http://127.0.0.1:1420"
_origins = os.environ.get("CORS_ORIGINS", _default_origins).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def bearer_auth(request: Request, call_next):
    """Local auth: if APP_TOKEN is set, require it on every request except the
    health probe. No token configured (pure dev) = open on loopback only."""
    token = os.environ.get("APP_TOKEN")
    if token and request.url.path != "/health":
        if request.headers.get("authorization") != f"Bearer {token}":
            return JSONResponse(
                status_code=401,
                content={"error": {"code": "unauthorized", "message": "Invalid token"}},
            )
    return await call_next(request)


app.include_router(health.router)
app.include_router(analyze.router)
app.include_router(models.router)
app.include_router(documents.router)
