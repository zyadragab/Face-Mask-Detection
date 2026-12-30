"""Shared test helpers.

Files named *_stubs.py use a STAND-IN detector and classifier (fast, no models needed): they test the
API, WebSocket protocol, geometry and statistics. Files named test_real_*.py use the REAL checkpoint
and/or REAL YuNet and are skipped automatically when those are not available.
"""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from app.config import BACKEND_DIR, Settings
from app.core.pipeline import FaceMaskPipeline
from app.core.types import Detection, Prediction
from app.main import create_app

CLASS_NAMES = {0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}


class StubDetector:
    """Returns fixed faces. `faces` can be replaced per test. Black frames -> no faces."""
    def __init__(self):
        self.faces = None   # None = three default faces
        self.calls = []

    def detect(self, frame, score_threshold=None):
        self.calls.append(score_threshold)
        if frame.mean() < 1:
            return []
        h, w = frame.shape[:2]
        if self.faces is not None:
            return list(self.faces)
        return [Detection(w * 0.05, h * 0.2, w * 0.2, h * 0.4, 0.97),
                Detection(w * 0.40, h * 0.2, w * 0.2, h * 0.4, 0.91),
                Detection(w * 0.85, h * 0.2, w * 0.2, h * 0.4, 0.80)]   # overhangs the right edge


class StubClassifier:
    """Cycles with_mask -> without_mask -> incorrect; records the crops it receives."""
    class_names = CLASS_NAMES
    image_size = (128, 128)
    device = "cpu"
    epoch = 35
    checkpoint_sha256 = "stub"

    def __init__(self):
        self.crops = []
        self.forced = None   # list of probability tuples to return instead

    def predict(self, faces):
        out = []
        for i, img in enumerate(faces):
            assert isinstance(img, Image.Image) and img.size == (128, 128) and img.mode == "RGB"
            self.crops.append(img)
            if self.forced is not None:
                p = self.forced[i]
            else:
                p = [0.02, 0.02, 0.02]
                p[i % 3] = 0.96
            out.append(Prediction(int(np.argmax(p)), tuple(p)))
        return out


@pytest.fixture
def settings(tmp_path):
    return Settings(video_temp_dir=tmp_path / "videos", max_image_mb=1, max_video_mb=5,
                    warmup_on_start=False)


@pytest.fixture
def detector():
    return StubDetector()


@pytest.fixture
def classifier():
    return StubClassifier()


@pytest.fixture
def pipeline(detector, classifier, settings):
    return FaceMaskPipeline(detector, classifier, settings)


@pytest.fixture
def client(settings, pipeline):
    from fastapi.testclient import TestClient
    with TestClient(create_app(settings=settings, pipeline=pipeline)) as c:
        yield c


def jpeg(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image)[1].tobytes()


@pytest.fixture
def scene():
    return np.full((480, 640, 3), 200, np.uint8)


@pytest.fixture
def black():
    return np.zeros((100, 100, 3), np.uint8)


# ----- real-model helpers --------------------------------------------------------------
def real_checkpoint_path() -> Path:
    return Path(os.environ.get("CHECKPOINT_PATH", BACKEND_DIR.parent / "model_weights" / "best_model.pth"))


def real_yunet_path() -> Path:
    return Path(os.environ.get("YUNET_MODEL_PATH",
                               BACKEND_DIR / "models" / "face_detection_yunet_2023mar.onnx"))
