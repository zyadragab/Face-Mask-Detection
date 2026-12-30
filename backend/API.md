# API contract (for the frontend)

Base URL (local): `http://127.0.0.1:8000` · WebSocket base: `ws://127.0.0.1:8000` · Interactive docs for the HTTP endpoints: `/docs`
(Swagger does **not** list WebSocket routes; `/ws/live` and `/ws/video/{id}` exist and are described below.)

CORS: any `http://localhost:<port>` or `http://127.0.0.1:<port>` origin is allowed (extra origins via `CORS_EXTRA_ORIGINS`).

## Shared data structures

**Face**
```json
{ "id": 1,
  "bbox": {"x": 120, "y": 80, "width": 96, "height": 118},
  "class_index": 0,
  "class_name": "with_mask",
  "label": "With Mask",
  "confidence": 98.73,
  "probabilities": {"with_mask": 98.73, "without_mask": 0.9, "mask_weared_incorrect": 0.37},
  "detection_score": 94.1,
  "color": "#00C800" }
```
| field | meaning |
|---|---|
| `bbox` | pixels, origin top-left, **in the coordinates of the returned `annotated_image`** (`frame_width` x `frame_height`); always inside the image |
| `class_name` | `with_mask` (0) · `without_mask` (1) · `mask_weared_incorrect` (2). Exactly these three. |
| `label` / `color` | `With Mask` `#00C800` green · `Without Mask` `#E60000` red · `Mask Worn Incorrectly` `#FF8C00` orange |
| `confidence` | the model's **softmax probability of the predicted class, in percent** (never adjusted) |
| `probabilities` | softmax probability of each class, percent (sum ≈ 100) |
| `detection_score` | YuNet's confidence that this is a face, percent |

Faces are ordered left to right; `id` is the position in that order within the frame (it is **not** a tracking id).

**Statistics** — always for **the current image/frame only**, never cumulative:
`{"total_faces": 3, "with_mask": 1, "without_mask": 1, "incorrect_mask": 1}`

**No face found** — not an error: `faces: []`, all statistics `0`, `message: "No face detected"`, and the unchanged image.

**Frame result** (used by all three input methods): `message`, `frame_width`, `frame_height`, `faces[]`, `statistics`,
`processing_time_ms` (detect + crop + classify + annotate), `timings_ms` (`queue_wait`, `detect`, `crop_preprocess`, `classify`, `annotate`, `encode`),
`annotated_image` (`"data:image/jpeg;base64,..."`, usable directly as an `<img src>`).

**Errors (HTTP)** always have the shape `{"detail": "<message>"}` (validation errors `422` have FastAPI's list form in `detail`).

| status | when |
|---|---|
| 400 | file is not a valid image / not a readable video / empty file |
| 413 | file larger than `MAX_IMAGE_MB` (20) / `MAX_VIDEO_MB` (500) |
| 415 | video extension not in `.mp4 .avi .mov .mkv .webm .m4v .wmv` |
| 404 | `DELETE` of an unknown `video_id` |
| 422 | missing `file` field or out-of-range query parameter |
| 503 | models are not loaded |
| 500 | unexpected server error (`{"detail": "Internal server error."}`; details are in the server log) |

---

## `GET /health`
```json
{"status": "ok", "device": "cpu", "classes": {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 2},
 "checkpoint_epoch": 35, "checkpoint_sha256": "18fb29...", "detector": "OpenCV YuNet",
 "detection_score_threshold": 0.6, "crop_margin": 0.15, "crop_square": false,
 "opencv_version": "4.11.0", "warmup_ms": {"detect": 12.0, "classify_first": 34.0, "classify_batch3": 78.0}}
```
Use it to check that the backend is up before connecting.

## `POST /api/image/predict` — image upload
`multipart/form-data`, field **`file`** (JPEG/PNG/BMP/WebP). Optional query parameters:

| param | default | |
|---|---|---|
| `score_threshold` | server setting (0.6) | YuNet threshold 0–1 |
| `crop_margin` | server setting (0.15) | 0–1 |
| `return_image` | `true` | `false` omits `annotated_image` |

```
curl.exe -X POST "http://127.0.0.1:8000/api/image/predict?score_threshold=0.5" -F "file=@C:\photos\group.jpg"
```
```js
const form = new FormData(); form.append("file", fileInput.files[0]);
const r = await fetch("http://127.0.0.1:8000/api/image/predict", { method: "POST", body: form });
if (!r.ok) throw new Error((await r.json()).detail);
const result = await r.json();          // result.annotated_image -> <img src>
```
Response `200` — frame result plus `success: true`:
```json
{"success": true, "message": null, "frame_width": 1280, "frame_height": 720,
 "faces": [ /* Face objects */ ],
 "statistics": {"total_faces": 3, "with_mask": 1, "without_mask": 1, "incorrect_mask": 1},
 "processing_time_ms": 42.5,
 "timings_ms": {"queue_wait": 0.0, "detect": 15.2, "crop_preprocess": 1.1, "classify": 24.0, "annotate": 0.6, "encode": 6.9},
 "annotated_image": "data:image/jpeg;base64,/9j/4AAQ..."}
```

## `WebSocket /ws/live` — live camera
Optional query: `?score_threshold=0.5&crop_margin=0.2` (invalid values close the socket with code 1008).

* **Client → server:** one frame per message, **binary** JPEG/PNG bytes (a text message with base64 or a `data:` URL is also accepted).
* **Server → client**, one JSON text message per *processed* frame:
```json
{"type": "frame", "frame_id": 12, "dropped_frames": 5, "message": null,
 "frame_width": 640, "frame_height": 480, "faces": [ ... ], "statistics": {...},
 "processing_time_ms": 38.1, "timings_ms": {...}, "annotated_image": "data:image/jpeg;base64,..."}
```
  or `{"type": "error", "message": "The data is not a valid or supported image."}` for one bad frame (the socket stays open).
* **Flow control:** only the newest waiting frame is processed; older ones are dropped (`dropped_frames` = total dropped so far). Frames whose longest side exceeds `STREAM_MAX_SIDE` (960) are downscaled, so `frame_width/height` (and all `bbox` values) refer to the returned image. Recommended client loop: send the next frame only after receiving the previous result (see README sketch).
* Close the socket to stop. There is no handshake message; the first server message is the first result.

## Video upload

**1. `POST /api/video/upload`** — `multipart/form-data`, field `file`.
```json
{"video_id": "9f2c...32hex", "filename": "clip.mp4", "width": 1280, "height": 720, "fps": 30.0,
 "frame_count": 900, "duration_seconds": 30.0, "stream_url": "/ws/video/9f2c..."}
```
Stored temporarily. Videos older than `VIDEO_TTL_MINUTES` (60) are removed the next time the server starts or any video is uploaded; you can also remove one right away with `DELETE`. Replaying within that time just reconnects to the same id.

**2. `WebSocket /ws/video/{video_id}`** — optional query `?score_threshold=&crop_margin=`. The server pushes (no client messages needed):
```json
{"type": "info", "video_id": "...", "width": 1280, "height": 720, "fps": 30.0, "frame_count": 900,
 "duration_seconds": 30.0, "frame_stride": 2, "output_fps": 15.0}
{"type": "frame", "frame_index": 0, "timestamp_seconds": 0.0, "progress": 0.0011,
 "message": null, "frame_width": 960, "frame_height": 540, "faces": [...], "statistics": {...},
 "processing_time_ms": 41.0, "timings_ms": {...}, "annotated_image": "data:image/jpeg;base64,..."}
{"type": "end", "processed_frames": 450, "skipped_frames": 449}
```
Errors: `{"type": "error", "message": "Video not found. Upload it again."}` followed by a close.

* Frames arrive **continuously at the video's own speed**; draw each `annotated_image` as it arrives (e.g. into an `<img>` or `<canvas>`) and show that message's `statistics`.
* `statistics` and `faces` belong to **that frame only**. Nothing is accumulated, and the stream is not a one-time analysis.
* Frame skipping: only every `frame_stride`-th frame is processed (`output_fps` = fps / stride, at most `VIDEO_MAX_OUTPUT_FPS`); if the server is slower than real time it jumps ahead to the frame that is due, so playback never lags. `frame_index`/`timestamp_seconds` tell you where you are. `progress` is `null` if the container does not report a frame count.
* Close the socket to cancel; the server stops and releases the file.

**3. `DELETE /api/video/{video_id}`** → `204` (or `404`). Optional cleanup.

## Example: `scripts/test_client.py`
`python scripts\test_client.py image|live|video PATH` exercises every endpoint above with plain Python (`requests` + `websockets`) and is a working reference implementation of the protocol.
