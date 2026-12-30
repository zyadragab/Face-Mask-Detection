"""Builds the JSON payloads sent to the frontend."""
from __future__ import annotations

import time

from ..core.pipeline import FrameResult
from .images import encode_jpeg_data_url


def frame_payload(result: FrameResult, jpeg_quality: int, include_image: bool = True) -> dict:
    """Result fields shared by the image, live and video responses (current frame only)."""
    image, encode_ms = None, 0.0
    if include_image:
        start = time.perf_counter()
        image = encode_jpeg_data_url(result.annotated, jpeg_quality)
        encode_ms = round((time.perf_counter() - start) * 1000, 1)
    return {
        "message": result.message,
        "frame_width": result.frame_width,
        "frame_height": result.frame_height,
        "faces": [f.to_dict() for f in result.faces],
        "statistics": result.statistics,
        "processing_time_ms": result.processing_time_ms,
        "timings_ms": {**result.timings_ms, "encode": encode_ms},
        "annotated_image": image,
    }
