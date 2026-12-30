r"""Controlled PROXY evaluation of YuNet + crop settings on the labelled 128x128 dataset images.

    python scripts\diagnostics\evaluate_crops.py --csv "D:\Face Mask Detection Project\splits\test.csv" ^
        --path-from "/content/drive/MyDrive/Face Mask Detection Project" --path-to "D:\Face Mask Detection Project"
    python scripts\diagnostics\evaluate_crops.py --root "D:\...\Dataset" --limit 100 --margins 0 0.1 0.2

Input: either the test.csv split (columns image_path, class_name, label; use --path-from/--path-to to
rewrite the Colab paths) or a --root folder with with_mask / without_mask / mask_weared_incorrect subfolders.

What it measures (REAL models):
  1. Baseline: FaceMaskCNN directly on the 128x128 images (the Notebook 05 path). On the full test split this
     should reproduce the 99.67% test accuracy, which confirms the backend's preprocessing and class mapping.
  2. YuNet detection rate per class and score threshold, so you can see whether masked faces are missed.
  3. For each crop setting: accuracy of  YuNet -> crop -> resize -> FaceMaskCNN  on the faces YuNet found,
     next to the baseline accuracy on THE SAME images.

Limits (read before trusting the numbers): the dataset images are already tight 128x128 face crops, so each is
placed on a grey canvas for detection. This shows how detection + re-cropping + resizing change predictions on
faces with known labels. It cannot tell you how well the system works on real scenes; that needs labelled
full photos or live testing. Nothing is modified.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))   # the backend folder

import cv2
import numpy as np
from PIL import Image

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]
THRESHOLDS = [0.3, 0.5, 0.6, 0.7, 0.9]


def load_items(args):
    items = []
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = row["image_path"]
                if args.path_from:
                    path = path.replace(args.path_from, args.path_to or "")
                items.append((Path(path.replace("/", "\\") if sys.platform == "win32" else path), int(row["label"])))
    else:
        for idx, name in enumerate(CLASSES):
            for p in sorted((Path(args.root) / name).glob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    items.append((p, idx))
    if args.limit:   # same number per class, deterministic
        kept = []
        for idx in range(3):
            kept += [it for it in items if it[1] == idx][: args.limit]
        items = kept
    return items


def accuracy(pred, true):
    return float(np.mean(np.array(pred) == np.array(true))) * 100 if len(true) else float("nan")


def run(items, pipeline, margins, squares, interps, score, out_csv=None, pad=64):
    classifier = pipeline.classifier
    mean_bgr = tuple(int(round(m * 255)) for m in (0.378135, 0.411746, 0.485696))   # dataset mean colour

    images, labels = [], []
    for path, label in items:
        data = np.fromfile(str(path), np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            print("skipping unreadable image:", path)
            continue
        images.append(cv2.resize(bgr, (128, 128)) if bgr.shape[:2] != (128, 128) else bgr)
        labels.append(label)
    labels = np.array(labels)
    print(f"{len(images)} images ({', '.join(f'{c}: {int((labels == i).sum())}' for i, c in enumerate(CLASSES))})")

    # 1. baseline: the Notebook 05 path, no detection
    rgb = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images]
    base_pred = []
    for i in range(0, len(rgb), 64):
        base_pred += [p.class_index for p in classifier.predict(rgb[i:i + 64])]
    base_pred = np.array(base_pred)
    print(f"\n1. Baseline, FaceMaskCNN directly on the images: accuracy {accuracy(base_pred, labels):.2f}%")

    # 2. detection on a grey canvas, once at the lowest threshold
    canvases = [cv2.copyMakeBorder(im, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=mean_bgr) for im in images]
    detections = [pipeline.detector.detect(c, min(THRESHOLDS)) for c in canvases]
    print("\n2. YuNet detection rate (>=1 face found), by class and score threshold:")
    print(f"   {'threshold':>9} | " + "  ".join(f"{c:>21}" for c in CLASSES))
    for thr in THRESHOLDS:
        cells = []
        for k in range(3):
            idx = np.where(labels == k)[0]
            found = sum(any(d.score >= thr for d in detections[i]) for i in idx)
            cells.append(f"{found / max(1, len(idx)) * 100:20.1f}%")
        print(f"   {thr:9.2f} | " + "  ".join(cells))

    # 3. crop settings: best detection (>= score) per image
    best = {}
    for i, dets in enumerate(detections):
        ok = [d for d in dets if d.score >= score]
        if ok:
            box = pipeline._clamp_box(max(ok, key=lambda d: d.score), *canvases[i].shape[:2][::-1])
            if box:
                best[i] = box
    idx = np.array(sorted(best))
    print(f"\n3. Crop settings (score threshold {score}); {len(idx)} of {len(images)} images had a face detected")
    if not len(idx):
        return
    print(f"   baseline accuracy on these same images: {accuracy(base_pred[idx], labels[idx]):.2f}%")
    print(f"   {'margin':>6} {'crop':>8} {'interp':>9} | {'accuracy':>8}  " + "  ".join(f"{c[:12]:>12}" for c in CLASSES))
    rows = []
    for interp in interps:
        pipeline.settings.crop_resize_interpolation = interp
        for square in squares:
            for margin in margins:
                crops = [pipeline.make_crop(canvases[i], best[i], margin, square) for i in idx]
                pred = []
                for j in range(0, len(crops), 64):
                    pred += [p.class_index for p in classifier.predict(crops[j:j + 64])]
                pred = np.array(pred)
                per = [accuracy(pred[labels[idx] == k], labels[idx][labels[idx] == k]) for k in range(3)]
                rows.append([margin, "square" if square else "stretch", interp, accuracy(pred, labels[idx])] + per)
                print(f"   {margin:6.2f} {rows[-1][1]:>8} {interp:>9} | {rows[-1][3]:7.2f}%  " + "  ".join(f"{v:11.1f}%" for v in per))
    if out_csv:
        Path(out_csv).parent.mkdir(exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["margin", "crop", "interpolation", "accuracy"] + [f"acc_{c}" for c in CLASSES])
            w.writerows(rows)
        print("\nsaved:", out_csv)


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="test.csv split file")
    src.add_argument("--root", help="dataset folder with one subfolder per class")
    ap.add_argument("--path-from", help="text to replace in the CSV image paths (e.g. the Colab prefix)")
    ap.add_argument("--path-to", help="replacement text (e.g. your local dataset folder)")
    ap.add_argument("--limit", type=int, default=0, help="use at most N images per class (faster)")
    ap.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.1, 0.15, 0.2, 0.3])
    ap.add_argument("--interps", nargs="+", default=["bicubic"],
                    choices=["nearest", "bilinear", "bicubic", "lanczos", "box"])
    ap.add_argument("--score", type=float, default=0.6, help="YuNet score threshold used for step 3")
    args = ap.parse_args()

    from app.config import get_settings
    from app.core.pipeline import build_pipeline
    settings = get_settings()
    settings.warmup_on_start = False
    pipeline = build_pipeline(settings)
    out = Path(__file__).resolve().parent.parent / "test_outputs" / "evaluate_crops.csv"
    run(load_items(args), pipeline, args.margins, (False, True), args.interps, args.score, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
