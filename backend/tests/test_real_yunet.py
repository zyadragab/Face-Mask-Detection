"""Tests with REAL YuNet. Skipped when the YuNet file is missing; the image test additionally needs
TEST_FACE_IMAGE=<path to a photo that contains at least one clearly visible face>."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.detector import MIN_MODEL_BYTES, YUNET_SHA256, YuNetDetector, ensure_yunet_model
from .conftest import real_yunet_path

YUNET = real_yunet_path()
needs_yunet = pytest.mark.skipif(not YUNET.is_file() or YUNET.stat().st_size < MIN_MODEL_BYTES,
                                 reason=f"YuNet model not found: {YUNET}")


def test_missing_or_pointer_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="face_detection_yunet"):
        ensure_yunet_model(tmp_path / "missing.onnx", auto_download=False)
    pointer = tmp_path / "pointer.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\n")   # what a bad download looks like
    with pytest.raises(FileNotFoundError):
        ensure_yunet_model(pointer, auto_download=False)


@needs_yunet
def test_model_file_is_the_official_one():
    import hashlib
    assert hashlib.sha256(YUNET.read_bytes()).hexdigest() == YUNET_SHA256


@needs_yunet
def test_blank_image_has_no_faces():
    det = YuNetDetector(YUNET, 0.6, 0.3, 5000, 1280)
    assert det.detect(np.full((480, 640, 3), 127, np.uint8)) == []


@needs_yunet
@pytest.mark.skipif(not os.environ.get("TEST_FACE_IMAGE"), reason="set TEST_FACE_IMAGE to a photo with a face")
def test_real_detection_on_a_real_photo():
    img = cv2.imdecode(np.fromfile(os.environ["TEST_FACE_IMAGE"], np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    faces = YuNetDetector(YUNET, 0.6, 0.3, 5000, 1280).detect(img)
    assert len(faces) >= 1
    assert all(0 <= f.score <= 1 and f.w > 0 and f.h > 0 for f in faces)
    # large images are detected on a downscaled copy: boxes must still be in ORIGINAL coordinates
    big = cv2.resize(img, (w * 2, h * 2))
    faces_big = YuNetDetector(YUNET, 0.6, 0.3, 5000, 400).detect(big)
    assert len(faces_big) >= 1 and max(f.x + f.w for f in faces_big) <= big.shape[1] * 1.05
