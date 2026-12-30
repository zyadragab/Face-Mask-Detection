"""Response models (used for validation and the interactive /docs page)."""
from __future__ import annotations

from pydantic import BaseModel


class BBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class FaceOut(BaseModel):
    id: int
    bbox: BBox
    class_index: int
    class_name: str                    # with_mask | without_mask | mask_weared_incorrect
    label: str                         # With Mask | Without Mask | Mask Worn Incorrectly
    confidence: float                  # softmax confidence of the predicted class, percent
    probabilities: dict[str, float]    # softmax probability per class, percent
    detection_score: float             # YuNet face detection confidence, percent
    color: str                         # box color as hex


class Statistics(BaseModel):
    total_faces: int = 0
    with_mask: int = 0
    without_mask: int = 0
    incorrect_mask: int = 0


class ImagePredictionResponse(BaseModel):
    success: bool = True
    message: str | None = None         # "No face detected" when nothing was found
    frame_width: int
    frame_height: int
    faces: list[FaceOut]
    statistics: Statistics
    processing_time_ms: float          # detect + crop + classify + annotate
    timings_ms: dict[str, float] = {}  # queue_wait, detect, crop_preprocess, classify, annotate, encode
    annotated_image: str | None = None  # data:image/jpeg;base64,...


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    stream_url: str                    # WebSocket path to connect to for processing


class HealthResponse(BaseModel):
    status: str
    device: str
    classes: dict[str, int]
    checkpoint_epoch: int
    checkpoint_sha256: str
    detector: str
    detection_score_threshold: float
    crop_margin: float
    crop_square: bool
    opencv_version: str
    warmup_ms: dict[str, float] | None = None
