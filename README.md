<div align="center">
 
# Face Mask Detection System
 
Finds the faces in an image, webcam feed or video and classifies each one as wearing a mask, not wearing one, or wearing it incorrectly.
 
![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-custom%20CNN-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet-5C3EE8?logo=opencv&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white)
 
[Overview](#overview) · [Architecture](#system-architecture) · [Performance](#model-performance--evaluation) · [Setup](#installation--setup) · [API](#api-documentation)
 
</div>
 
## Overview
 
A mask check that only answers "mask or no mask" misses a common case: a mask that is worn but leaves the nose or mouth exposed. This project treats that as a class of its own.
 
A pretrained **OpenCV YuNet** detector locates faces, and **FaceMaskCNN**, a convolutional network trained from scratch in PyTorch, classifies each face crop. A FastAPI backend serves the pipeline to a React dashboard.
 
| Class | Name in code | Label in the API | Box colour |
|---|---|---|---|
| With mask | `with_mask` | With Mask | Green |
| Without mask | `without_mask` | Without Mask | Red |
| Mask worn incorrectly | `mask_weared_incorrect` | Mask Worn Incorrectly | Orange |
 
The web interface shows the third class as *Incorrect Mask*.
 
## Key Features
 
- **Multi-face detection** with YuNet; each face gets its own box, label and class probabilities.
- **Image analysis:** drag and drop an image, view per-face confidence and counts, and toggle the box overlay.
- **Live camera:** webcam frames are sent over a WebSocket, one at a time, so a queue does not build up. The client retries if the connection drops.
- **Video analysis:** upload a video and watch processed frames stream back, skipping frames when processing falls behind.
- **Dashboard:** model facts and the live backend status from `/health`.
- **Tunable inference:** detection threshold, crop margin, crop shape, device and upload limits are configurable.
- **Checked model loading:** strict weight loading, with class mapping, input size and normalisation verified at startup.
- **Reproducible ML code:** notebooks, the equivalent scripts in `src/`, and the split files.
 
## System Architecture
 
```mermaid
flowchart LR
    subgraph UI["React + TypeScript frontend"]
        IMG[Image Analysis]
        CAM[Live Camera]
        VID[Video Analysis]
    end
 
    subgraph API["FastAPI backend"]
        R1["POST /api/image/predict"]
        R2["WS /ws/live"]
        R3["POST /api/video/upload"]
        R4["WS /ws/video/{id}"]
        subgraph P["Shared inference pipeline"]
            D[YuNet face detection] --> C["Crop with margin, resize to 128×128"]
            C --> M[FaceMaskCNN]
            M --> O[Boxes, labels, probabilities, counts]
        end
    end
 
    IMG --> R1
    CAM <--> R2
    VID --> R3 --> R4
    R4 --> VID
    R1 --> P
    R2 --> P
    R4 --> P
```
 
**Per image or frame**
 
1. YuNet detects faces (score threshold 0.6, NMS 0.3). Images with a longest side above 1280 px are downscaled for detection only.
2. Each box is expanded by 15% on every side, cropped, converted to RGB and resized to 128×128.
3. The crops are normalised and classified in batches by FaceMaskCNN.
4. The backend returns boxes, labels, softmax probabilities, detection scores and per-frame counts.
 
**Frontend and backend**
 
| Input | Transport | What the UI draws |
|---|---|---|
| Image | `multipart/form-data` POST | Boxes on the original image |
| Live camera | WebSocket, binary JPEG frames in, JSON out | Boxes over the local video |
| Video | HTTP upload, then a WebSocket stream | Annotated frames sent by the server |
 
The classifier has no "not a face" class, so every box YuNet returns is assigned one of the three labels.
 
## Model Architecture
 
`FaceMaskCNN` is defined in [`src/architecture.py`](src/architecture.py), which both training and the backend import.
 
| Stage | Layers | Output (C × H × W) |
|---|---|---|
| Input | RGB image | 3 × 128 × 128 |
| Block 1 | 2 × (3×3 Conv → BatchNorm → ReLU), 2×2 MaxPool | 32 × 64 × 64 |
| Block 2 | Same pattern | 64 × 32 × 32 |
| Block 3 | Same pattern | 128 × 16 × 16 |
| Block 4 | Same pattern | 256 × 8 × 8 |
| Head | Global average pooling → Dropout (0.4) → Linear | 3 logits |
 
**Trainable parameters:** 1,173,987
 
**Preprocessing:** pixels are scaled to [0, 1] and normalised with statistics from the training set:
 
```text
mean = [0.485696, 0.411746, 0.378135]
std  = [0.271880, 0.246902, 0.245319]
```
 
**Training configuration**
 
| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimiser | AdamW (learning rate 1e-3, weight decay 1e-4) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 3) |
| Early stopping | Validation loss, patience 8 |
| Batch size / maximum epochs | 32 / 50 |
| Augmentation (training only) | Horizontal flip, ±10° rotation, ±20% brightness and contrast |
| Seed | 42 |
 
Training stopped after 43 epochs. The saved checkpoint is from **epoch 35**, which had the lowest validation loss (0.0254, with 99.00% validation accuracy).
 
## Dataset
 
The dataset holds **8,982 RGB PNG face crops**, all 128×128, in three balanced classes of 2,994 images each.
 
| Split | With mask | Without mask | Incorrect | Total | Share |
|---|---:|---:|---:|---:|---:|
| Train | 2,387 | 2,395 | 2,395 | 7,177 | 79.9% |
| Validation | 303 | 299 | 300 | 902 | 10.0% |
| Test | 304 | 300 | 299 | 903 | 10.1% |
 
The split is stratified. The data contains 155 redundant, pixel-identical copies; identical images were grouped before splitting so that they cannot appear in more than one split.
 
**The images are not included in this repository.** Only the split files in [`splits/`](splits) are. To train or evaluate, place the images like this:
 
```text
dataset/
├── with_mask/
├── without_mask/
└── mask_weared_incorrect/
```
 
## Model Performance & Evaluation
 
Results on the 903-image test split, using the epoch 35 checkpoint. Sources: [`results/`](results).
 
| Test accuracy | Test loss | Macro precision | Macro recall | Macro F1 |
|:---:|:---:|:---:|:---:|:---:|
| **99.67%** (900 / 903) | 0.0084 | 99.67% | 99.67% | 99.67% |
 
**Classification report**
 
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `with_mask` | 0.9967 | 0.9967 | 0.9967 | 304 |
| `without_mask` | 0.9967 | 0.9933 | 0.9950 | 300 |
| `mask_weared_incorrect` | 0.9967 | 1.0000 | 0.9983 | 299 |
| Macro average | 0.9967 | 0.9967 | 0.9967 | 903 |
| Weighted average | 0.9967 | 0.9967 | 0.9967 | 903 |
 
**Confusion matrix** (rows: true class, columns: predicted class)
 
| | With mask | Without mask | Incorrect |
|---|---:|---:|---:|
| **With mask** | 303 | 1 | 0 |
| **Without mask** | 1 | 298 | 1 |
| **Incorrect** | 0 | 0 | 299 |
 
> [!IMPORTANT]
> These figures measure the classifier on pre-cropped images from the same dataset. They do **not** measure the full system on arbitrary photos, webcam frames or video, where YuNet finds and crops the faces first. End-to-end accuracy, the crop settings and the detection threshold have not been validated on labelled real-world data.
 
## Results & Visualizations
 
### Test evaluation
 
![Test evaluation dashboard](visualization/final%20test%20evaluation%20dashboard.png)
 
### Confusion matrix and error analysis
 
![Confusion matrix and prediction analysis](visualization/confusion%20matrix%20analysis.png)
 
### Training and validation curves
 
![Training and validation loss and accuracy](visualization/curves%20of%20both.png)
 
### Training history and learning rate
 
![Training history with learning-rate schedule](visualization/training%20journey.png)
 
## Tech Stack
 
| Category | Technologies |
|---|---|
| Languages | Python, TypeScript |
| Machine learning | PyTorch, torchvision, scikit-learn, NumPy, pandas |
| Computer vision | OpenCV (YuNet), Pillow |
| Backend | FastAPI, Uvicorn, Pydantic, WebSockets |
| Frontend | React 18, React Router, Vite, Tailwind CSS, Lucide |
| Tools | Jupyter / Google Colab, Matplotlib, pytest, Vitest, Git LFS |
 
## Project Structure
 
```text
Face-Mask-Detection/
├── backend/
│   ├── app/              FastAPI app: routers, schemas, inference pipeline
│   ├── models/           YuNet ONNX model (Git LFS)
│   ├── scripts/          Setup check, test client, diagnostics
│   ├── tests/            pytest suite
│   └── API.md            HTTP and WebSocket contract
├── frontend/src/         React pages, components, hooks, API services
├── src/                  Preprocessing, architecture, training, evaluation
├── notebooks/            Five notebooks, from exploration to evaluation
├── splits/               Train, validation and test CSV files
├── model_weights/        Trained checkpoint (Git LFS)
├── results/              Metrics, predictions, training history
├── visualization/        Evaluation and training figures
└── requirements.txt      Backend and ML dependencies
```
 
## Installation & Setup
 
### Prerequisites
 
- Python 3.10, 3.11 or 3.12 (64-bit)
- Node.js 20 LTS or newer
- [Git LFS](https://git-lfs.com/)
- A webcam, for live detection only
 
A GPU is optional for inference.
 
### 1. Clone the repository
 
```bash
git lfs install
git clone https://github.com/zyadragab/Face-Mask-Detection.git
cd Face-Mask-Detection
git lfs pull
```
 
Without `git lfs pull`, the model files may be small text pointers and the backend will not load the checkpoint.
 
### 2. Set up and run the backend
 
From the project root:
 
```bash
python -m venv venv
 
# Windows (Command Prompt)
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
 
pip install -r requirements.txt
 
cd backend
python scripts/check_setup.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
 
On Windows, `backend\start_backend.bat` also starts the server, but it expects the virtual environment at `backend\venv`. For that layout, follow [`backend/README.md`](backend/README.md).
 
### 3. Set up and run the frontend
 
In a second terminal, from the project root:
 
```bash
cd frontend
npm install
npm run dev
```
 
Open <http://localhost:5173>. The sidebar shows **Backend connected** once `/health` responds.
 
### 4. Environment variables (optional)
 
The defaults work for a local run. To change them, copy the example file to `.env` in the same folder (`copy` on Windows, `cp` on macOS and Linux).
 
| File | Variable | Default | Purpose |
|---|---|---|---|
| `frontend/.env` | `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Backend address |
| `backend/.env` | `CHECKPOINT_PATH` | `../model_weights/best_model.pth` | Classifier weights |
| `backend/.env` | `YUNET_MODEL_PATH` | `models/face_detection_yunet_2023mar.onnx` | Detector model |
| `backend/.env` | `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `backend/.env` | `DETECTION_SCORE_THRESHOLD` | `0.6` | Lower values find more faces, with more false positives |
| `backend/.env` | `CROP_MARGIN` | `0.15` | Extra space around each face box |
| `backend/.env` | `CORS_EXTRA_ORIGINS` | empty | Additional allowed origins |
 
See [`backend/.env.example`](backend/.env.example) for all settings. The `src/` scripts also read `FACEMASK_DATASET_ROOT`, `FACEMASK_SPLITS_DIR` and `FACEMASK_MODEL_DIR` from the shell environment.
 
### Model files
 
| Model | Path | Notes |
|---|---|---|
| FaceMaskCNN checkpoint | `model_weights/best_model.pth` | About 14 MB, Git LFS |
| YuNet detector | `backend/models/face_detection_yunet_2023mar.onnx` | About 230 KB, Git LFS; downloaded automatically if missing or still a pointer |
 
### Training and evaluation (optional)
 
With the dataset in `dataset/`, run from the project root:
 
```bash
python -m src.preprocessing                      # verify or create the splits
python -m src.train --model-dir runs/new-model   # train without replacing the shipped checkpoint
python -m src.evaluate                           # evaluate the shipped checkpoint
```
 
Evaluation output is written to `model_weights/results/`. Keep the test split out of any tuning.
 
### Tests
 
```bash
# Backend, from backend/
pip install -r requirements-dev.txt
python -m pytest
 
# Frontend, from frontend/
npm test
npm run typecheck
```
 
## Usage
 
| Page | Steps |
|---|---|
| **Image Analysis** | Upload a JPEG, PNG, BMP or WebP (up to 20 MB), then select **Analyze image**. |
| **Live Camera** | Select **Start camera** and allow camera access. Open the app on `localhost`. |
| **Video Analysis** | Choose an MP4, AVI, MOV, MKV, WebM, M4V or WMV file (up to 500 MB), then select **Analyze video**. |
 
Counts on the live and video pages describe the current frame only. Faces are not tracked between frames. Speed depends on your hardware, the frame size and the number of faces.
 
## API Documentation
 
With the backend running, interactive documentation for the HTTP endpoints is at <http://127.0.0.1:8000/docs>. Swagger does not list WebSocket routes; the full contract is in [`backend/API.md`](backend/API.md).
 
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model status and active configuration |
| `POST` | `/api/image/predict` | Detect and classify every face in an image |
| `WS` | `/ws/live` | Send camera frames, receive results |
| `POST` | `/api/video/upload` | Store a video temporarily and get its ID |
| `WS` | `/ws/video/{video_id}` | Stream processed video frames |
| `DELETE` | `/api/video/{video_id}` | Delete an uploaded video |
 
Example:
 
```bash
curl -X POST "http://127.0.0.1:8000/api/image/predict?return_image=false" -F "file=@photo.jpg"
```
 
In Windows PowerShell, use `curl.exe`. The API has no authentication and is intended for local use.
 
## Future Improvements
 
- Build a labelled set of full photos and video frames to measure end-to-end accuracy.
- Use it to choose the crop margin, crop shape and detection threshold.
- Test across lighting, camera angles, mask types and a more diverse set of people.
- Reject low-confidence or non-face detections.
- Add face tracking to keep identities and counts stable across video frames.
- Verify live camera and video analysis on more browsers and hardware.
- Add continuous integration and container-based setup.
 
## Author
 
**GitHub:** [@zyadragab](https://github.com/zyadragab) · **Repository:** [Face-Mask-Detection](https://github.com/zyadragab/Face-Mask-Detection)
