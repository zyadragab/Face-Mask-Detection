r"""Per-stage timing of the full pipeline (YuNet + FaceMaskCNN) with REAL models.

    python scripts\diagnostics\benchmark.py
    python scripts\diagnostics\benchmark.py --image C:\path\photo1.jpg --image C:\path\group.jpg --runs 10
    python scripts\diagnostics\benchmark.py --image C:\path\group.jpg --device cpu --threads 4

Prints versions/device, model load time, warm-up time, and for every input the FIRST call (cold) and the
median of the following calls (steady state) for each stage: detect, crop_preprocess, classify, annotate,
encode. Send this output if the backend feels slow: it shows which stage is responsible.
"""
import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # the backend folder

import cv2
import numpy as np

STAGES = ["detect", "crop_preprocess", "classify", "annotate", "encode"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", action="append", default=[], help="photo to time (repeatable)")
    ap.add_argument("--runs", type=int, default=10, help="steady-state runs per input")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: PyTorch's choice)")
    args = ap.parse_args()

    import torch
    from app.config import get_settings
    from app.core.pipeline import build_pipeline
    from app.utils.images import limit_size
    from app.utils.messages import frame_payload

    settings = get_settings()
    settings.warmup_on_start = False
    if args.device:
        settings.device = args.device
    if args.threads:
        torch.set_num_threads(args.threads)

    print(f"Python {platform.python_version()} | {platform.platform()} | CPU cores: {os.cpu_count()}")
    print(f"torch {torch.__version__} (threads {torch.get_num_threads()}, CUDA available: {torch.cuda.is_available()})"
          f" | OpenCV {cv2.__version__} (threads {cv2.getNumThreads()})")

    t = time.perf_counter()
    pipeline = build_pipeline(settings)
    print(f"Models loaded in {time.perf_counter() - t:.2f} s | classifier device: {pipeline.classifier.device}")
    t = time.perf_counter()
    warm = pipeline.warm_up()
    print(f"Warm-up {(time.perf_counter() - t) * 1000:.0f} ms: {warm}\n")

    inputs = [("blank 640x480 (no face)", np.full((480, 640, 3), 127, np.uint8))]
    for path in args.image:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"Skipping unreadable image: {path}")
            continue
        inputs.append((f"{Path(path).name} {img.shape[1]}x{img.shape[0]}", img))

    header = "".join(f"{s:>16}" for s in STAGES) + f"{'total':>9}{'faces':>7}"
    print(f"{'input':<34}{'':<8}{header}")
    for name, frame in inputs:
        rows = []
        for i in range(args.runs + 1):
            r = pipeline.process(frame)
            enc = frame_payload(r, settings.image_jpeg_quality)["timings_ms"]["encode"]
            rows.append([r.timings_ms[s] if s != "encode" else enc for s in STAGES] + [r.processing_time_ms, len(r.faces)])
        def line(tag, row):
            print(f"{name:<34}{tag:<8}" + "".join(f"{v:>16.1f}" for v in row[:5]) + f"{row[5]:>9.1f}{int(row[6]):>7}")
        line("cold", rows[0])
        line("steady", [statistics.median(c) for c in zip(*rows[1:])])
    print("\ncold = first call on this input (new image size); steady = median of the next runs. Times in ms.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
