# Face Mask Detection – Backend

FastAPI backend combining **OpenCV YuNet** (face detection) with the trained **FaceMaskCNN** (classification) for
**image upload**, **live camera** (WebSocket) and **video upload** (WebSocket stream).

Per frame: `YuNet → crop each face (+margin) → 128×128 RGB → Normalize → FaceMaskCNN → softmax → boxes + statistics`.
The trained model is never modified: the checkpoint is opened read-only and loaded with `strict=True`.

**Frontend developers: see [API.md](API.md)** for the complete request/response contract.

## Folder structure

```
<project root>\
  backend\
    app\                 main.py, config.py, schemas.py, core\ (classifier, detector, pipeline, annotate, types), routers\, utils\
    models\              the YuNet .onnx (downloaded here automatically if missing)
    tests\               pytest suite (see "Tests")
    scripts\             check_setup.py, test_client.py, diagnostics\ (benchmark.py, inspect_crops.py, evaluate_crops.py)
    API.md  README.md  requirements.txt  requirements-dev.txt  .env.example  pytest.ini  start_backend.bat
  src\                   shared Python package; src\architecture.py is the single FaceMaskCNN definition used by the backend
  model_weights\         best_model.pth (the trained checkpoint, read-only for the backend)
```
The backend imports `FaceMaskCNN` from `src\architecture.py` in the project root and reads the checkpoint from
`model_weights\best_model.pth` (one level above this folder). Keep `backend`, `src` and `model_weights` side by side.

## Setup (Windows 10/11, Command Prompt)

Requires **64-bit Python 3.10, 3.11 or 3.12**. Use a folder path without non-English characters.

```bat
cd C:\path\to\backend
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```
1. The trained checkpoint is `model_weights\best_model.pth` in the project root (one level above `backend`). Use another location with `CHECKPOINT_PATH` in `.env`.
2. The official YuNet model is downloaded automatically on first start and verified by SHA-256. If you have no internet,
   save it manually in `backend\models\` from
   `https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx`.
3. Verify (loads both models, strict checkpoint load, runs a test frame):
```bat
python scripts\check_setup.py
```
> `pip install torch` on Windows gives the **CPU** build, which is enough for this small model. For an NVIDIA GPU, install the CUDA build from pytorch.org first.
> OpenCV is pinned below 5 (`opencv-python>=4.8,<5`): YuNet is validated by OpenCV on the 4.x line; OpenCV 5.x was not validated.

## Start

```bat
start_backend.bat
```
or `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` (works from any folder when you add `--app-dir C:\path\to\backend`).
Startup loads both models and runs a **warm-up** (the first real request is then not slowed by one-time initialisation); the
log shows the warm-up times. Open **http://127.0.0.1:8000/docs** (HTTP endpoints) and `/health`.
A missing or corrupt model file stops startup with a message saying which file and where to get it.

## Quick manual test (no frontend)

```bat
python scripts\test_client.py image C:\path\photo.jpg
python scripts\test_client.py live  C:\path\photo.jpg --frames 30
python scripts\test_client.py video C:\path\clip.mp4
```
Results are saved in `scripts\test_outputs\`.

## Tests

```bat
pip install -r requirements-dev.txt
python -m pytest
```
| tests | what they use |
|---|---|
| `test_api_stubs`, `test_live_ws_stubs`, `test_video_stubs`, `test_pipeline_stubs` | **stand-in** detector + classifier: HTTP API, WebSocket protocol, video streaming/cleanup, geometry, statistics. They do **not** validate the models. |
| `test_real_model` | the **real checkpoint** and PyTorch: strict load, class mapping, normalization, input size, softmax, determinism, checkpoint unchanged. Skipped if `model_weights\best_model.pth` is missing. |
| `test_real_yunet` | the **real YuNet** file (official SHA-256, blank image has no faces). `set TEST_FACE_IMAGE=C:\path\photo.jpg` adds a real-photo detection test. Skipped if the file is missing. |
| `test_startup_errors` | clear errors for missing/corrupt model files |

## If it is slow or a prediction looks wrong

Every response contains `timings_ms` (`detect`, `crop_preprocess`, `classify`, `annotate`, `encode`) so the slow stage is visible. For a full picture:
```bat
python scripts\diagnostics\benchmark.py --image C:\path\group.jpg --runs 10
```
It prints versions, device, thread counts, model load and warm-up time, and cold vs steady-state time per stage. Options: `--device cpu`, `--threads N`.

To see what FaceMaskCNN is actually given for a face, with different crop margins and square/stretched crops:
```bat
python scripts\diagnostics\inspect_crops.py C:\path\photo.jpg --margins 0 0.1 0.15 0.2 0.3
```
To compare crop settings on labelled data and check YuNet's detection rate on masked faces (proxy test on your 128×128 dataset images; read the limits in the script header):
```bat
python scripts\diagnostics\evaluate_crops.py --csv "D:\...\splits\test.csv" --path-from "/content/drive/MyDrive/Face Mask Detection Project" --path-to "D:\...\Face Mask Detection Project"
```
With the full test split, its baseline line should reproduce the **99.67%** test accuracy.

## Configuration (`.env`, restart after changes)

| Setting | Default | Notes |
|---|---|---|
| `CHECKPOINT_PATH` | `../model_weights/best_model.pth` | Relative paths are resolved against the `backend` folder; absolute paths are used as given. |
| `YUNET_MODEL_PATH` | `models/face_detection_yunet_2023mar.onnx` | Same rule. |
| `DETECTION_SCORE_THRESHOLD` | 0.6 | YuNet confidence; lower finds more masked/small faces but adds false positives. Not yet validated on real data. |
| `CROP_MARGIN` | 0.15 | Extra space on **each side** of the YuNet box. See "Crop settings". |
| `CROP_SQUARE` | false | `true` makes the crop window square instead of stretching the box to 128×128. |
| `CROP_RESIZE_INTERPOLATION` | bicubic | nearest / bilinear / bicubic / lanczos / box. |
| `DETECTION_MAX_SIDE` | 1280 | detection runs on a downscaled copy of big images; crops come from the full image. |
| `STREAM_MAX_SIDE` | 960 | live/video frames larger than this are downscaled. |
| `VIDEO_MAX_OUTPUT_FPS` | 15 | maximum processed frames per second for video. |
| `WARMUP_ON_START` | true | |
| `DEVICE` | auto | `cpu` / `cuda`. |
| `MAX_IMAGE_MB` / `MAX_VIDEO_MB` / `VIDEO_TTL_MINUTES` | 20 / 500 / 60 | upload limits and temporary-video lifetime. |

Paths are resolved relative to the `backend` folder, not the current directory.

## Crop settings: what is and is not known

The training images were already 128×128 face crops (Notebook 02 did no detection, cropping or resizing), so detecting a face and re-cropping it is
**not identical** to the training input. The backend keeps the approved model, class mapping, normalization and `eval_transform` exactly, and
changes only how the crop is produced. Current defaults (margin 0.15, bicubic, stretched) are **provisional**:
* A one-photo sensitivity check with the real model showed interpolation hardly matters, while very large margins (0.5) change the prediction;
  small margins (0–0.2) were stable. One photo is not evidence about real-world accuracy.
* The best margin / square setting must be chosen with labelled data (`evaluate_crops.py`) or live testing; this has **not** been done yet.

## Other notes

* Models are shared and used by one request at a time (fine for local single-user use). The classifier has no "not a face" class: every box YuNet returns is labelled with one of the three classes.
* Temporary videos live in `backend\temp\videos` and are removed after `VIDEO_TTL_MINUTES` (checked at startup and on each upload) or with `DELETE /api/video/{id}`.
* No credentials or secrets are used or stored. Logs contain request paths and processing errors, not image content.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Checkpoint not found` | Put `best_model.pth` in the project's `model_weights\` folder or set `CHECKPOINT_PATH`. |
| `weights_only` / state_dict load error | `pip install --upgrade torch torchvision`. |
| YuNet download fails / "probably corrupt" | Delete `models\face_detection_yunet_2023mar.onnx` and restart, or save it manually (URL above). |
| `cv2 has no attribute FaceDetectorYN` | `pip install "opencv-python>=4.8,<5"`; don't install `opencv-contrib-python` as well. |
| Requests take many seconds | Run `scripts\diagnostics\benchmark.py` and send the output. |
| Video "cannot be opened" | Re-encode to H.264 `.mp4`. |
| Port 8000 in use | Add `--port 8001` and use that port in the URLs. |
