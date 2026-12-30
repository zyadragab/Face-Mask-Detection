from __future__ import annotations

import cv2
from fastapi import APIRouter, Request

from ..schemas import HealthResponse
from .deps import get_pipeline, get_settings_from

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Confirms the models are loaded and shows the active configuration."""
    pipeline = get_pipeline(request)
    settings = get_settings_from(request)
    classifier = pipeline.classifier
    return HealthResponse(
        status="ok",
        device=str(classifier.device),
        classes={name: idx for idx, name in classifier.class_names.items()},
        checkpoint_epoch=getattr(classifier, "epoch", -1),
        checkpoint_sha256=getattr(classifier, "checkpoint_sha256", ""),
        detector="OpenCV YuNet",
        detection_score_threshold=settings.detection_score_threshold,
        crop_margin=settings.crop_margin,
        crop_square=settings.crop_square,
        opencv_version=cv2.__version__,
        warmup_ms=getattr(pipeline, "warmup_ms", None),
    )
