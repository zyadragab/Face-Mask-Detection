"""Shared helpers for the routers."""
from __future__ import annotations

from fastapi import HTTPException, Request, WebSocket

from ..config import Settings
from ..core.pipeline import FaceMaskPipeline


def get_pipeline(request: Request) -> FaceMaskPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")
    return pipeline


def get_settings_from(app_state_holder: Request | WebSocket) -> Settings:
    return app_state_holder.app.state.settings
