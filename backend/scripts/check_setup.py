r"""Verifies the installation WITHOUT starting the server.

Run from the backend folder:   python scripts\check_setup.py

Checks: the checkpoint loads into FaceMaskCNN with strict=True and matches the approved
class mapping / normalization / parameter count, YuNet loads, and a dummy image runs
through the whole pipeline. Nothing is modified (the checkpoint is opened read-only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from app.config import get_settings
from app.core.classifier import CLASS_TO_IDX, IMAGE_SIZE, NORM_MEAN, NORM_STD
from app.core.pipeline import build_pipeline


def main() -> int:
    settings = get_settings()
    print(f"OpenCV {cv2.__version__}")
    print(f"Checkpoint : {settings.checkpoint_path}")
    print(f"YuNet model: {settings.yunet_model_path}")
    try:
        pipeline = build_pipeline(settings)
    except Exception as exc:
        print(f"\nSETUP FAILED: {exc}")
        return 1

    c = pipeline.classifier
    print("\nCheckpoint loaded with strict=True")
    print(f"  epoch            : {c.epoch}")
    if c.best_val_accuracy is not None:
        print(f"  val accuracy     : {c.best_val_accuracy:.2%}")
    print(f"  sha256           : {c.checkpoint_sha256}")
    print(f"  device           : {c.device}")
    print(f"  class mapping    : {CLASS_TO_IDX}")
    print(f"  input size       : {IMAGE_SIZE} RGB")
    print(f"  normalization    : mean={NORM_MEAN} std={NORM_STD}")

    blank = np.full((480, 640, 3), 127, dtype=np.uint8)
    result = pipeline.process(blank)
    print(f"\nPipeline ran on a blank 640x480 image: {len(result.faces)} faces "
          f"({result.message or 'ok'}), {result.processing_time_ms} ms")
    print(f"Crop margin: {settings.crop_margin} | YuNet score threshold: {settings.detection_score_threshold}")
    print("\nSETUP OK. Start the server with start_backend.bat")
    return 0


if __name__ == "__main__":
    sys.exit(main())
