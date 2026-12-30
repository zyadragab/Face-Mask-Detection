"""Full inference pipeline:  frame -> YuNet -> crop + preprocess -> FaceMaskCNN -> annotate."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from ..config import Settings
from .annotate import CLASS_STYLE, draw_faces
from .types import Detection, Prediction

logger = logging.getLogger(__name__)

PIL_RESAMPLE = {
    "nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
    "lanczos": Image.LANCZOS, "box": Image.BOX,
}
NO_FACE_MESSAGE = "No face detected"


class _Detector(Protocol):
    def detect(self, frame: np.ndarray, score_threshold: float | None = None) -> list[Detection]: ...


class _Classifier(Protocol):
    class_names: dict[int, str]
    image_size: tuple[int, int]
    device: object
    def predict(self, faces: list[Image.Image]) -> list[Prediction]: ...


@dataclass
class FaceResult:
    id: int
    x: int
    y: int
    width: int
    height: int
    class_index: int
    class_name: str
    label: str
    confidence: float                 # softmax probability of the predicted class, in percent
    probabilities: dict[str, float]   # softmax probability per class, in percent
    detection_score: float            # YuNet face confidence, in percent
    color: str                        # hex color matching the drawn box

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "bbox": {"x": self.x, "y": self.y, "width": self.width, "height": self.height},
            "class_index": self.class_index,
            "class_name": self.class_name,
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": self.probabilities,
            "detection_score": self.detection_score,
            "color": self.color,
        }


@dataclass
class FrameResult:
    frame_width: int
    frame_height: int
    faces: list[FaceResult]
    statistics: dict[str, int]        # CURRENT frame only
    annotated: np.ndarray             # BGR; the unchanged frame when no face is found
    processing_time_ms: float         # detect + crop + classify + annotate (excludes waiting for the lock)
    message: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


def empty_statistics() -> dict[str, int]:
    return {"total_faces": 0, "with_mask": 0, "without_mask": 0, "incorrect_mask": 0}


class FaceMaskPipeline:
    def __init__(self, detector: _Detector, classifier: _Classifier, settings: Settings):
        self.detector = detector
        self.classifier = classifier
        self.settings = settings
        self._lock = threading.Lock()   # YuNet and the shared model are used by one request at a time
        self.warmup_ms: dict[str, float] | None = None

    # ------------------------------------------------------------------------------
    def _clamp_box(self, d: Detection, width: int, height: int) -> tuple[int, int, int, int] | None:
        x1, y1 = max(0, round(d.x)), max(0, round(d.y))
        x2, y2 = min(width, round(d.x + d.w)), min(height, round(d.y + d.h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        return x1, y1, x2, y2

    @staticmethod
    def crop_window(width: int, height: int, box: tuple[int, int, int, int],
                    margin: float, square: bool) -> tuple[int, int, int, int]:
        """Crop window (x1, y1, x2, y2) inside a width x height image.

        The box grows by `margin` of its own width/height on every side. With `square=True` the
        window becomes a square with the longer side (shifted back inside the image rather than
        clipped, so it stays square whenever the image is large enough)."""
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cw, ch = (x2 - x1) * (1 + 2 * margin), (y2 - y1) * (1 + 2 * margin)
        if square:
            side = min(max(cw, ch), width, height)
            left = min(max(cx - side / 2, 0), width - side)
            top = min(max(cy - side / 2, 0), height - side)
            right, bottom = left + side, top + side
        else:
            left, top, right, bottom = cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2
        wx1, wy1 = max(0, round(left)), max(0, round(top))
        wx2, wy2 = min(width, round(right)), min(height, round(bottom))
        if wx2 - wx1 < 2 or wy2 - wy1 < 2:     # cannot happen for a valid box; fall back to the box
            return box
        return wx1, wy1, wx2, wy2

    def make_crop(self, frame: np.ndarray, box: tuple[int, int, int, int], margin: float,
                  square: bool | None = None) -> Image.Image:
        """Crop (BGR frame) -> RGB -> PIL image resized to the model input size (128x128)."""
        h, w = frame.shape[:2]
        square = self.settings.crop_square if square is None else square
        x1, y1, x2, y2 = self.crop_window(w, h, box, margin, square)
        rgb = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb).resize(self.classifier.image_size,
                                           PIL_RESAMPLE[self.settings.crop_resize_interpolation])

    # ------------------------------------------------------------------------------
    def process(self, frame: np.ndarray, score_threshold: float | None = None,
                crop_margin: float | None = None) -> FrameResult:
        """Detect, classify and annotate every face in one BGR frame."""
        h, w = frame.shape[:2]
        margin = self.settings.crop_margin if crop_margin is None else crop_margin

        queued = time.perf_counter()
        with self._lock:
            t0 = time.perf_counter()
            detections = self.detector.detect(frame, score_threshold)
            t1 = time.perf_counter()
            boxes, scores, crops = [], [], []
            for d in sorted(detections, key=lambda det: (det.x, det.y)):   # stable left-to-right order
                box = self._clamp_box(d, w, h)
                if box is None:
                    continue
                boxes.append(box)
                scores.append(d.score)
                crops.append(self.make_crop(frame, box, margin))
            t2 = time.perf_counter()
            predictions = self.classifier.predict(crops) if crops else []
            t3 = time.perf_counter()

        faces: list[FaceResult] = []
        statistics = empty_statistics()
        for i, (box, score, pred) in enumerate(zip(boxes, scores, predictions), start=1):
            name = self.classifier.class_names[pred.class_index]
            label, _, color_hex, _, stat_key = CLASS_STYLE[name]
            statistics["total_faces"] += 1
            statistics[stat_key] += 1
            faces.append(FaceResult(
                id=i, x=box[0], y=box[1], width=box[2] - box[0], height=box[3] - box[1],
                class_index=pred.class_index, class_name=name, label=label,
                confidence=round(pred.probabilities[pred.class_index] * 100, 2),
                probabilities={self.classifier.class_names[j]: round(p * 100, 2)
                               for j, p in enumerate(pred.probabilities)},
                detection_score=round(score * 100, 2), color=color_hex,
            ))

        annotated = draw_faces(frame, faces) if faces else frame
        t4 = time.perf_counter()
        ms = lambda a, b: round((b - a) * 1000, 1)
        return FrameResult(
            frame_width=w, frame_height=h, faces=faces, statistics=statistics, annotated=annotated,
            processing_time_ms=ms(t0, t4),
            message=None if faces else NO_FACE_MESSAGE,
            timings_ms={"queue_wait": ms(queued, t0), "detect": ms(t0, t1), "crop_preprocess": ms(t1, t2),
                        "classify": ms(t2, t3), "annotate": ms(t3, t4)},
        )

    def warm_up(self) -> dict[str, float]:
        """One dummy detection and classification, so the first real request is not slowed by
        one-time initialisation. Returns the time each step took (also logged)."""
        blank = np.full((480, 640, 3), 127, dtype=np.uint8)
        dummy = Image.new("RGB", self.classifier.image_size, (127, 127, 127))
        with self._lock:
            t0 = time.perf_counter()
            self.detector.detect(blank)
            t1 = time.perf_counter()
            self.classifier.predict([dummy])
            t2 = time.perf_counter()
            self.classifier.predict([dummy] * 3)
            t3 = time.perf_counter()
        self.warmup_ms = {"detect": round((t1 - t0) * 1000, 1), "classify_first": round((t2 - t1) * 1000, 1),
                          "classify_batch3": round((t3 - t2) * 1000, 1)}
        logger.info("Warm-up (ms): %s", self.warmup_ms)
        return self.warmup_ms


def build_pipeline(settings: Settings) -> FaceMaskPipeline:
    """Load YuNet and FaceMaskCNN. Imports are local so tests can use stand-ins without torch."""
    from .classifier import FaceMaskClassifier
    from .detector import YuNetDetector, ensure_yunet_model

    ensure_yunet_model(settings.yunet_model_path, settings.auto_download_yunet)
    detector = YuNetDetector(
        settings.yunet_model_path, settings.detection_score_threshold,
        settings.detection_nms_threshold, settings.detection_top_k, settings.detection_max_side,
    )
    classifier = FaceMaskClassifier(settings.checkpoint_path, settings.device)
    pipeline = FaceMaskPipeline(detector, classifier, settings)
    if settings.warmup_on_start:
        pipeline.warm_up()
    return pipeline
