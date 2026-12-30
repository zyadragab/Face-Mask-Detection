"""OpenCV YuNet face detector wrapper."""
from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .types import Detection

logger = logging.getLogger(__name__)

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
MIN_MODEL_BYTES = 100_000   # the real file is ~230 KB; a git-lfs pointer file is tiny
# SHA-256 of the official file, taken from the git-lfs pointer in the OpenCV Zoo repository.
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_yunet_model(model_path: Path, auto_download: bool = True) -> None:
    """Make sure the YuNet ONNX file exists, downloading the official one if allowed."""
    model_path = Path(model_path)
    if model_path.is_file() and model_path.stat().st_size >= MIN_MODEL_BYTES:
        if _sha256(model_path) != YUNET_SHA256:
            logger.warning("%s is not the official face_detection_yunet_2023mar.onnx (SHA-256 differs). "
                           "It will be used anyway; delete it to download the official file.", model_path)
        return
    manual = (f"Download it in a browser from:\n  {YUNET_URL}\n"
              f"and save it as:\n  {model_path}")
    if not auto_download:
        raise FileNotFoundError(f"YuNet model not found: {model_path}\n{manual}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading the official YuNet model to %s", model_path)
    try:
        urllib.request.urlretrieve(YUNET_URL, model_path)
    except Exception as exc:
        raise RuntimeError(f"Automatic YuNet download failed ({exc}).\n{manual}") from exc
    if model_path.stat().st_size < MIN_MODEL_BYTES:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"The downloaded YuNet file is too small (git-lfs pointer?).\n{manual}")
    if _sha256(model_path) != YUNET_SHA256:
        model_path.unlink(missing_ok=True)
        raise RuntimeError(f"The downloaded YuNet file is corrupt (SHA-256 mismatch).\n{manual}")


class YuNetDetector:
    """Not thread-safe: callers must serialize access (the pipeline does this with a lock)."""

    def __init__(self, model_path: Path, score_threshold: float, nms_threshold: float,
                 top_k: int, max_side: int):
        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(f"OpenCV {cv2.__version__} has no FaceDetectorYN; install opencv-python>=4.8.")
        self.max_side = max_side
        self.default_score_threshold = score_threshold
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(model_path), "", (320, 320), score_threshold, nms_threshold, top_k
            )
        except cv2.error as exc:
            raise RuntimeError(
                f"OpenCV could not load the YuNet model {model_path}: the file is probably corrupt or not "
                f"the YuNet ONNX file. Delete it and restart to download the official one, or download it from:\n"
                f"  {YUNET_URL}\n(OpenCV said: {str(exc).strip().splitlines()[0][:200]})"
            ) from exc

    def detect(self, frame: np.ndarray, score_threshold: float | None = None) -> list[Detection]:
        """Detect all faces in a BGR image. Boxes are returned in the coordinates of `frame`."""
        h, w = frame.shape[:2]
        scale, work = 1.0, frame
        if self.max_side > 0 and max(h, w) > self.max_side:
            scale = self.max_side / max(h, w)
            work = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

        wh, ww = work.shape[:2]
        self._detector.setInputSize((ww, wh))
        self._detector.setScoreThreshold(
            float(self.default_score_threshold if score_threshold is None else score_threshold)
        )
        _, faces = self._detector.detect(work)
        if faces is None:
            return []
        return [Detection(x=float(f[0]) / scale, y=float(f[1]) / scale,
                          w=float(f[2]) / scale, h=float(f[3]) / scale, score=float(f[14]))
                for f in faces]
