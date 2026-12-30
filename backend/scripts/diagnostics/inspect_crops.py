r"""Shows exactly what FaceMaskCNN receives for each detected face, for several crop settings.

    python scripts\diagnostics\inspect_crops.py C:\path\photo.jpg
    python scripts\diagnostics\inspect_crops.py C:\path\photo.jpg --margins 0 0.1 0.2 0.3 --score 0.5

For every face a contact sheet is saved to scripts\test_outputs\: columns = crop margins, top row =
stretched crop (current default), bottom row = square crop. Each tile shows the predicted class and the
softmax confidence. Use it to see whether a crop cuts off the mouth/chin or includes too much background.
It changes nothing and is only a diagnostic: it does not pick settings for you.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # the backend folder

import cv2
import numpy as np

SHORT = {"with_mask": "mask", "without_mask": "NO mask", "mask_weared_incorrect": "incorrect"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--score", type=float, default=None, help="YuNet score threshold")
    args = ap.parse_args()

    from app.config import get_settings
    from app.core.pipeline import build_pipeline

    settings = get_settings()
    settings.warmup_on_start = False
    pipeline = build_pipeline(settings)
    frame = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    h, w = frame.shape[:2]
    detections = pipeline.detector.detect(frame, args.score)
    out_dir = Path(__file__).resolve().parent.parent / "test_outputs"
    out_dir.mkdir(exist_ok=True)
    print(f"{len(detections)} face(s) detected in {args.image} ({w}x{h})")

    for n, det in enumerate(sorted(detections, key=lambda d: d.x), start=1):
        box = pipeline._clamp_box(det, w, h)
        if box is None:
            continue
        print(f"\nFace {n}: box x={box[0]} y={box[1]} w={box[2]-box[0]} h={box[3]-box[1]}  YuNet score {det.score:.3f}")
        print(f"  {'margin':>6} {'crop':>8} | with_mask  without_mask  incorrect")
        rows = []
        for square in (False, True):
            tiles = []
            for margin in args.margins:
                crop = pipeline.make_crop(frame, box, margin, square)
                pred = pipeline.classifier.predict([crop])[0]
                p = [x * 100 for x in pred.probabilities]
                print(f"  {margin:6.2f} {'square' if square else 'stretch':>8} | {p[0]:8.1f}  {p[1]:11.1f}  {p[2]:9.1f}")
                tile = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR).copy()
                name = SHORT[pipeline.classifier.class_names[pred.class_index]]
                cv2.putText(tile, f"m={margin} {'sq' if square else 'st'}", (3, 13), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(tile, f"{name} {max(p):.0f}%", (3, 123), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        path = out_dir / f"{Path(args.image).stem}_face{n}_crops.png"
        cv2.imwrite(str(path), np.vstack(rows))
        print("  saved:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
