"""Face Mask Detection backend (FastAPI).

Run from the `backend` folder:
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings, get_settings
from .core.pipeline import FaceMaskPipeline, build_pipeline
from .routers import health, image, live, video

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
logger = logging.getLogger("app")


def create_app(settings: Settings | None = None, pipeline: FaceMaskPipeline | None = None) -> FastAPI:
    """Build the app. `settings` and `pipeline` can be injected (used by tests)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        if pipeline is not None:
            app.state.pipeline = pipeline
        else:
            logger.info("Loading YuNet and FaceMaskCNN...")
            app.state.pipeline = build_pipeline(settings)   # raises a clear error if a file is missing
        settings.video_temp_dir.mkdir(parents=True, exist_ok=True)
        video.cleanup_old_videos(settings.video_temp_dir, settings.video_ttl_minutes)
        logger.info("Backend ready. API docs: http://127.0.0.1:8000/docs")
        yield
        app.state.pipeline = None

    app = FastAPI(
        title="Face Mask Detection API",
        description="YuNet face detection + FaceMaskCNN classification for images, live camera and video.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_origins=settings.extra_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(health.router)
    app.include_router(image.router)
    app.include_router(live.router)
    app.include_router(video.router)
    return app


app = create_app()
