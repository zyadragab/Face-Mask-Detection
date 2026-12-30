"""Image decoding, resizing and encoding helpers."""
from __future__ import annotations

import base64

import cv2
import numpy as np


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes (JPEG, PNG, BMP, WebP...) to a BGR array. Raises ValueError if invalid."""
    if not data:
        raise ValueError("Empty image data.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The data is not a valid or supported image.")
    return image


def limit_size(frame: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most `max_side` pixels (0 = no limit)."""
    h, w = frame.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return frame
    scale = max_side / max(h, w)
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def encode_jpeg_data_url(image: np.ndarray, quality: int) -> str:
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Could not encode the annotated image.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def decode_text_frame(text: str) -> bytes:
    """Decode a base64 string or a data URL (data:image/jpeg;base64,...) sent as a text message."""
    if text.startswith("data:"):
        text = text.split(",", 1)[-1]
    try:
        return base64.b64decode(text, validate=False)
    except Exception as exc:
        raise ValueError("The text message is not valid base64 image data.") from exc
