from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from ..schemas import ImagePredictionResponse
from ..utils.images import decode_image
from ..utils.messages import frame_payload
from .deps import get_pipeline, get_settings_from

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/image", tags=["image"])


@router.post("/predict", response_model=ImagePredictionResponse)
def predict_image(
    request: Request,
    file: UploadFile = File(..., description="Image file (JPEG, PNG, BMP, WebP)"),
    score_threshold: float | None = Query(None, ge=0.0, le=1.0,
                                          description="YuNet confidence threshold (default from settings)"),
    crop_margin: float | None = Query(None, ge=0.0, le=1.0,
                                      description="Crop margin per side as a fraction of the face box"),
    return_image: bool = Query(True, description="Include the annotated image (base64 JPEG) in the response"),
) -> ImagePredictionResponse:
    """Detect ALL faces in an uploaded image, classify each one, and return boxes, labels,
    confidence percentages, statistics and the annotated image."""
    pipeline = get_pipeline(request)
    settings = get_settings_from(request)

    limit = settings.max_image_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"Image is larger than {settings.max_image_mb} MB.")
    try:
        frame = decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result = pipeline.process(frame, score_threshold=score_threshold, crop_margin=crop_margin)
    return ImagePredictionResponse(
        success=True, **frame_payload(result, settings.image_jpeg_quality, include_image=return_image)
    )
