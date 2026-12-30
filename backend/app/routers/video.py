"""Video upload and processing.

1. POST /api/video/upload          -> stores the video, returns {"video_id", fps, ...}
2. WebSocket /ws/video/{video_id}  -> server decodes the video, processes frames, and streams them

Messages from the server (JSON text):
  {"type": "info",  "video_id", "width", "height", "fps", "frame_count", "duration_seconds",
                    "frame_stride", "output_fps"}                     (first message)
  {"type": "frame", "frame_index", "timestamp_seconds", "progress" (0-1), "message",
                    "frame_width", "frame_height", "faces": [...], "statistics": {...},
                    "processing_time_ms", "annotated_image": "data:image/jpeg;base64,..."}
  {"type": "end",   "processed_frames", "skipped_frames"}             (last message)
  {"type": "error", "message"}

Statistics in every "frame" message describe THAT frame only - nothing is accumulated.

Playback runs at the video's own speed. Only every `frame_stride`-th frame is processed
(limits the output to VIDEO_MAX_OUTPUT_FPS), and if processing is slower than real time
the server jumps ahead to the frame that is due, so the stream never falls behind.
Closing the WebSocket stops processing. Optional query parameters:
?score_threshold=0.5&crop_margin=0.2
"""
from __future__ import annotations

import asyncio
import logging
import math
import re
import time
import uuid
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect

from ..schemas import VideoUploadResponse
from ..utils.images import limit_size
from ..utils.messages import frame_payload
from .deps import get_settings_from

logger = logging.getLogger(__name__)
router = APIRouter(tags=["video"])

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
VIDEO_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
CHUNK = 1024 * 1024


def cleanup_old_videos(directory: Path, ttl_minutes: int) -> None:
    """Delete uploaded videos older than the configured time-to-live."""
    if not directory.is_dir():
        return
    cutoff = time.time() - ttl_minutes * 60
    for path in directory.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            logger.warning("Could not delete old video %s", path)


def find_video(directory: Path, video_id: str) -> Path | None:
    if not VIDEO_ID_PATTERN.match(video_id):
        return None
    matches = list(directory.glob(f"{video_id}.*"))
    return matches[0] if matches else None


def read_video_info(path: Path) -> dict | None:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        ok, _ = cap.read()
        if not ok:
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0 or fps > 240:
            fps = 25.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(float(fps), 3),
            "frame_count": max(frames, 0),
            "duration_seconds": round(frames / fps, 2) if frames > 0 else 0.0,
        }
    finally:
        cap.release()


# ------------------------------------------------------------------------------------
@router.post("/api/video/upload", response_model=VideoUploadResponse)
async def upload_video(request: Request, file: UploadFile = File(..., description="Video file")):
    """Store an uploaded video and return its id. Connect to `stream_url` to process it."""
    settings = get_settings_from(request)
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415,
                            detail=f"Unsupported video type '{extension}'. Use one of: "
                                   f"{', '.join(sorted(ALLOWED_EXTENSIONS))}")

    directory = settings.video_temp_dir
    directory.mkdir(parents=True, exist_ok=True)
    cleanup_old_videos(directory, settings.video_ttl_minutes)

    video_id = uuid.uuid4().hex
    path = directory / f"{video_id}{extension}"
    limit = settings.max_video_mb * 1024 * 1024
    written = 0
    try:
        with open(path, "wb") as out:
            while chunk := await file.read(CHUNK):
                written += len(chunk)
                if written > limit:
                    raise HTTPException(status_code=413,
                                        detail=f"Video is larger than {settings.max_video_mb} MB.")
                out.write(chunk)
        info = await asyncio.to_thread(read_video_info, path)
        if info is None:
            raise HTTPException(status_code=400,
                                detail="The file could not be opened as a video (unsupported codec or corrupt file).")
    except BaseException:
        path.unlink(missing_ok=True)
        raise

    return VideoUploadResponse(video_id=video_id, filename=file.filename or path.name,
                               stream_url=f"/ws/video/{video_id}", **info)


@router.delete("/api/video/{video_id}", status_code=204)
def delete_video(request: Request, video_id: str) -> None:
    """Delete an uploaded video (optional; old videos are also removed automatically)."""
    path = find_video(get_settings_from(request).video_temp_dir, video_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Video not found.")
    path.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------
@router.websocket("/ws/video/{video_id}")
async def stream_video(ws: WebSocket, video_id: str) -> None:
    pipeline = getattr(ws.app.state, "pipeline", None)
    settings = ws.app.state.settings
    await ws.accept()

    if pipeline is None:
        await ws.send_json({"type": "error", "message": "Models are not loaded."})
        await ws.close(code=1011)
        return
    path = find_video(settings.video_temp_dir, video_id)
    if path is None:
        await ws.send_json({"type": "error", "message": "Video not found. Upload it again."})
        await ws.close(code=1008)
        return
    try:
        params = {}
        for name in ("score_threshold", "crop_margin"):
            raw = ws.query_params.get(name)
            if raw is not None:
                params[name] = float(raw)
                if not 0.0 <= params[name] <= 1.0:
                    raise ValueError(f"{name} must be between 0 and 1.")
    except ValueError as exc:
        await ws.send_json({"type": "error", "message": str(exc)})
        await ws.close(code=1008)
        return

    info = read_video_info(path)
    cap = cv2.VideoCapture(str(path))
    if info is None or not cap.isOpened():
        cap.release()
        await ws.send_json({"type": "error", "message": "The video could not be opened."})
        await ws.close(code=1011)
        return

    fps, total = info["fps"], info["frame_count"]
    stride = max(1, math.ceil(fps / settings.video_max_output_fps))
    position = {"next_read": 0}          # index of the frame cap.read() would return next

    def step(index: int) -> dict | None:
        """Blocking: skip ahead to `index`, read it, process it. None at end of video."""
        while position["next_read"] < index:
            if not cap.grab():
                return None
            position["next_read"] += 1
        ok, frame = cap.read()
        if not ok:
            return None
        position["next_read"] += 1
        frame = limit_size(frame, settings.stream_max_side)
        result = pipeline.process(frame, **params)
        return {
            "type": "frame",
            "frame_index": index,
            "timestamp_seconds": round(index / fps, 3),
            "progress": round(min(1.0, (index + 1) / total), 4) if total else None,
            **frame_payload(result, settings.stream_jpeg_quality),
        }

    processed = skipped = 0
    try:
        await ws.send_json({"type": "info", "video_id": video_id, **info, "frame_stride": stride,
                            "output_fps": round(fps / stride, 2)})
        start = time.perf_counter()
        index = 0
        while not (total and index >= total):
            payload = await asyncio.to_thread(step, index)
            if payload is None:
                break
            await ws.send_json(payload)
            processed += 1

            elapsed = time.perf_counter() - start
            candidate = index + stride
            due = candidate / fps
            if total and candidate >= total:
                break
            if elapsed < due:
                await asyncio.sleep(due - elapsed)       # play at the video's own speed
                index = candidate
            else:                                        # behind schedule: jump to the due frame
                index = max(candidate, int(elapsed * fps))
            skipped += index - (payload["frame_index"] + 1)
        await ws.send_json({"type": "end", "processed_frames": processed, "skipped_frames": skipped})
    except (WebSocketDisconnect, RuntimeError):
        logger.info("Client disconnected from video stream %s", video_id)
    except Exception:
        logger.exception("Video processing failed")
        try:
            await ws.send_json({"type": "error", "message": "Video processing failed."})
        except Exception:
            pass
    finally:
        cap.release()
        try:
            await ws.close()
        except Exception:
            pass
