# Face Mask Detection

Classifies faces as **with_mask**, **without_mask** or **mask_weared_incorrect** with a CNN trained from scratch in PyTorch.
A FastAPI backend (OpenCV YuNet face detection + the CNN) serves images, live camera and video to a React frontend.

## Project structure

```
backend/          FastAPI app, tests, scripts and the YuNet model (see backend/README.md and backend/API.md)
src/              reusable Python code extracted from the notebooks
  preprocessing.py  splits, normalization, transforms, dataset, DataLoaders
  architecture.py   FaceMaskCNN (single definition, also imported by the backend)
  train.py          training pipeline
  evaluate.py       test-set evaluation
notebooks/        original Jupyter notebooks (exploration, preprocessing, architecture, training, evaluation)
splits/           train.csv, validation.csv, test.csv
model_weights/    best_model.pth, the trained checkpoint
frontend/         React app
dataset/          NOT in Git: put the images here (see "Dataset")
```

## Install

Python 3.10-3.12. From the project root:

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
`requirements.txt` includes the backend requirements. Backend-only setup and tests: see `backend/README.md`.

## Dataset

The images are not stored in the repository. Place them so the project root contains:

```
dataset/
  with_mask/  without_mask/  mask_weared_incorrect/
```
Use another location with the `FACEMASK_DATASET_ROOT` environment variable or the `--dataset-root` option.
The CSV files in `splits/` were created in Colab and contain Google Drive paths; `src` rebuilds each path from the
dataset folder, the class name and the file name, so the same CSV files work on any computer.

## Preprocessing, training, evaluation

Run from the project root:

```bat
python -m src.preprocessing      :: create/verify splits (existing CSV files are kept; --regenerate replaces them)
python -m src.train              :: writes model_weights\best_model.pth and training_history.csv
python -m src.evaluate           :: reads model_weights\best_model.pth, writes model_weights\results\
```
`src.train` refuses to overwrite an existing `best_model.pth` unless you pass `--overwrite`. Evaluate once on the final model;
the test set must not be used for tuning. All three accept `--help`.

## Backend

```bat
cd backend
copy .env.example .env
python scripts\check_setup.py
start_backend.bat
```
API docs: http://127.0.0.1:8000/docs. The backend loads `model_weights\best_model.pth` (read-only, `strict=True`) and the
FaceMaskCNN class from `src\architecture.py`.

## Model files

| File | Location | Notes |
|---|---|---|
| Trained checkpoint | `model_weights/best_model.pth` | Git LFS. Override for the backend with `CHECKPOINT_PATH`. |
| YuNet face detector | `backend/models/face_detection_yunet_2023mar.onnx` | Git LFS. Downloaded automatically if missing. Override with `YUNET_MODEL_PATH`. |

## Environment variables

| Variable | Used by | Default |
|---|---|---|
| `FACEMASK_DATASET_ROOT` | `src` | `<project root>/dataset` |
| `FACEMASK_SPLITS_DIR` | `src` | `<project root>/splits` |
| `FACEMASK_MODEL_DIR` | `src` | `<project root>/model_weights` |
| `CHECKPOINT_PATH` | backend | `../model_weights/best_model.pth` (relative to `backend/`) |
| `YUNET_MODEL_PATH` | backend | `models/face_detection_yunet_2023mar.onnx` (relative to `backend/`) |

All other backend settings (device, detection and crop settings, upload limits, CORS) are listed in `backend/.env.example`.
