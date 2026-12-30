"""
Standalone OpenCV YuNet face detection test.

Detects all faces in one image, draws bounding boxes with confidence scores,
saves the annotated image, and prints the face count and processing time.

This script is independent of FaceMaskCNN: it does not import PyTorch and does
not touch any model checkpoint or notebook.

Example:
    python yunet_test.py --image images\\group.jpg
    python yunet_test.py --image images\\group.jpg --score-threshold 0.5 --show
"""

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"

# Official OpenCV Zoo model (git-lfs file; GitHub redirects /raw/ to the real file).
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
MIN_MODEL_BYTES = 100_000  # the real file is ~230 KB; a git-lfs pointer is ~130 bytes

BOX_COLOR = (0, 200, 0)  # BGR
LANDMARK_COLORS = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone OpenCV YuNet face detection test.")
    p.add_argument("--image", required=True, help="Path to the input image.")
    p.add_argument("--model", default=str(DEFAULT_MODEL),
                   help="Path to the YuNet .onnx model (downloaded automatically if missing).")
    p.add_argument("--output", default=None,
                   help="Path for the annotated image. Default: outputs\\<name>_yunet.jpg")
    p.add_argument("--score-threshold", type=float, default=0.6,
                   help="Minimum detection confidence, 0-1 (default 0.6). Lower it to find "
                        "more faces (e.g. masked or small ones); raise it to cut false positives.")
    p.add_argument("--nms-threshold", type=float, default=0.3,
                   help="Non-maximum suppression IoU threshold (default 0.3).")
    p.add_argument("--top-k", type=int, default=5000,
                   help="Keep at most this many boxes before NMS (default 5000).")
    p.add_argument("--max-side", type=int, default=0,
                   help="If > 0, downscale the image so its longest side is at most this many "
                        "pixels before detection. Boxes are mapped back to the original size.")
    p.add_argument("--repeat", type=int, default=1,
                   help="Run detection N times and report the average time (default 1).")
    p.add_argument("--landmarks", action="store_true", help="Also draw the 5 facial landmarks.")
    p.add_argument("--show", action="store_true", help="Show the result in a window (press any key to close).")
    return p.parse_args()


def ensure_model(model_path: Path) -> None:
    """Download the official YuNet model if it is not already on disk."""
    if model_path.is_file() and model_path.stat().st_size >= MIN_MODEL_BYTES:
        return
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Model not found. Downloading official YuNet model to:\n  {model_path}")
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
    except Exception as exc:  # network errors, proxy, etc.
        sys.exit(
            f"ERROR: automatic download failed ({exc}).\n"
            f"Download the file manually from:\n  {MODEL_URL}\n"
            f"and save it as:\n  {model_path}"
        )
    if model_path.stat().st_size < MIN_MODEL_BYTES:
        model_path.unlink(missing_ok=True)
        sys.exit(
            "ERROR: the downloaded file is too small (probably a git-lfs pointer, not the model).\n"
            f"Download it manually in a browser from:\n  {MODEL_URL}\n"
            f"and save it as:\n  {model_path}"
        )
    print("Download complete.")


def read_image(path: Path) -> np.ndarray:
    """Read an image; works with non-ASCII Windows paths (cv2.imread does not)."""
    if not path.is_file():
        sys.exit(f"ERROR: image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"ERROR: could not decode image (unsupported or corrupt file): {path}")
    return img


def save_image(path: Path, img: np.ndarray) -> None:
    """Write an image; works with non-ASCII Windows paths (cv2.imwrite does not)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        sys.exit(f"ERROR: could not encode output image as '{ext}'.")
    buf.tofile(str(path))


def detect_faces(detector, image: np.ndarray, max_side: int):
    """Run YuNet. Returns (faces Nx15 in ORIGINAL image coordinates, seconds)."""
    h, w = image.shape[:2]
    scale = 1.0
    work = image
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / max(h, w)
        work = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))),
                          interpolation=cv2.INTER_AREA)

    wh, ww = work.shape[:2]
    detector.setInputSize((ww, wh))  # (width, height) - must match the image fed in

    start = time.perf_counter()
    _, faces = detector.detect(work)
    elapsed = time.perf_counter() - start

    if faces is None:
        return np.empty((0, 15), dtype=np.float32), elapsed
    faces = faces.copy()
    if scale != 1.0:
        faces[:, :14] /= scale  # box (4) + 5 landmarks (10) back to original size
    return faces, elapsed


def draw_faces(image: np.ndarray, faces: np.ndarray, draw_landmarks: bool) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    thickness = max(2, round(min(h, w) / 400))
    font_scale = max(0.5, min(h, w) / 900)

    for i, f in enumerate(faces, start=1):
        x, y, bw, bh = f[:4]
        score = float(f[14])
        x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
        x2, y2 = min(w - 1, int(round(x + bw))), min(h - 1, int(round(y + bh)))
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        label = f"{score * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        # Put the label above the box if there is room, otherwise inside it.
        ty = y1 - 6 if y1 - th - baseline - 6 >= 0 else y1 + th + 6
        cv2.rectangle(out, (x1, ty - th - baseline), (x1 + tw + 6, ty + baseline), BOX_COLOR, -1)
        cv2.putText(out, label, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), 1, cv2.LINE_AA)

        if draw_landmarks:
            for j, color in enumerate(LANDMARK_COLORS):
                lx, ly = int(round(f[4 + 2 * j])), int(round(f[5 + 2 * j]))
                cv2.circle(out, (lx, ly), max(2, thickness), color, -1)
    return out


def main() -> None:
    args = parse_args()

    if not hasattr(cv2, "FaceDetectorYN"):
        sys.exit(f"ERROR: OpenCV {cv2.__version__} has no FaceDetectorYN. "
                 "Install opencv-python 4.5.4 or newer.")
    if not 0.0 <= args.score_threshold <= 1.0:
        sys.exit("ERROR: --score-threshold must be between 0 and 1.")
    if args.repeat < 1:
        sys.exit("ERROR: --repeat must be at least 1.")

    image_path = Path(args.image)
    model_path = Path(args.model)
    ensure_model(model_path)
    image = read_image(image_path)
    h, w = image.shape[:2]

    # Input size is a placeholder here; detect_faces() sets the real size per image.
    detector = cv2.FaceDetectorYN.create(
        str(model_path), "", (w, h), args.score_threshold, args.nms_threshold, args.top_k
    )

    faces, elapsed = detect_faces(detector, image, args.max_side)
    times = [elapsed]
    for _ in range(args.repeat - 1):
        _, t = detect_faces(detector, image, args.max_side)
        times.append(t)

    annotated = draw_faces(image, faces, args.landmarks)

    out_path = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR / f"{image_path.stem}_yunet.jpg"
    save_image(out_path, annotated)

    print(f"Image:               {image_path}  ({w}x{h})")
    print(f"OpenCV version:      {cv2.__version__}")
    print(f"Score threshold:     {args.score_threshold}")
    print(f"Faces detected:      {len(faces)}")
    for i, f in enumerate(faces, start=1):
        print(f"  Face {i}: box(x,y,w,h)=({f[0]:.0f}, {f[1]:.0f}, {f[2]:.0f}, {f[3]:.0f})  "
              f"confidence={f[14] * 100:.1f}%")
    print(f"Detection time:      {times[0] * 1000:.1f} ms (first run, includes warm-up)")
    if args.repeat > 1:
        print(f"Average over {args.repeat} runs: {sum(times) / len(times) * 1000:.1f} ms")
    print(f"Annotated image saved to: {out_path}")

    if args.show:
        cv2.imshow("YuNet detection (press any key to close)", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
