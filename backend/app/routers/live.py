"""Live camera over WebSocket.

Protocol (/ws/live):
  client -> server : one camera frame per message, as BINARY JPEG/PNG bytes
                     (or as a TEXT message holding base64 / a data URL)
  server -> client : one JSON TEXT message per processed frame:
      {"type": "frame", "frame_id": n, "dropped_frames": d, "message": null | "No face detected",
       "frame_width", "frame_height", "faces": [...], "statistics": {...},
       "processing_time_ms", "annotated_image": "data:image/jpeg;base64,..."}
    or {"type": "error", "message": "..."} for a frame that could not be processed
    (the connection stays open).

Only the NEWEST waiting frame is processed: while the server is busy, older frames are
dropped, so the stream stays close to real time instead of building up a delay.
Optional query parameters: ?score_threshold=0.5&crop_margin=0.2
"""
from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, WebSocket

from ..utils.images import decode_image, decode_text_frame, limit_size
from ..utils.messages import frame_payload

logger = logging.getLogger(__name__)
router = APIRouter(tags=["live camera"])


def _float_param(ws: WebSocket, name: str) -> float | None:
    raw = ws.query_params.get(name)
    if raw is None:
        return None
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


@router.websocket("/ws/live")
async def live_camera(ws: WebSocket) -> None:
    pipeline = getattr(ws.app.state, "pipeline", None)
    settings = ws.app.state.settings
    if pipeline is None:
        await ws.close(code=1011, reason="Models are not loaded.")
        return
    try:
        score_threshold = _float_param(ws, "score_threshold")
        crop_margin = _float_param(ws, "crop_margin")
    except ValueError as exc:
        await ws.close(code=1008, reason=str(exc))
        return

    await ws.accept()

    latest: bytes | None = None
    new_frame = asyncio.Event()
    state = {"received": 0, "processed": 0, "closed": False}

    def process(data: bytes, frame_id: int, dropped: int) -> dict:
        frame = limit_size(decode_image(data), settings.stream_max_side)
        result = pipeline.process(frame, score_threshold=score_threshold, crop_margin=crop_margin)
        return {"type": "frame", "frame_id": frame_id, "dropped_frames": dropped,
                **frame_payload(result, settings.stream_jpeg_quality)}

    async def receiver() -> None:
        nonlocal latest
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                data = message.get("bytes")
                if data is None and message.get("text") is not None:
                    try:
                        data = decode_text_frame(message["text"])
                    except ValueError as exc:
                        await ws.send_json({"type": "error", "message": str(exc)})
                        continue
                if data:
                    state["received"] += 1
                    latest = data           # overwrites an older frame that was still waiting
                    new_frame.set()
        finally:
            state["closed"] = True
            new_frame.set()

    async def processor() -> None:
        nonlocal latest
        while True:
            await new_frame.wait()
            if state["closed"]:
                return
            new_frame.clear()
            data, latest = latest, None
            if data is None:
                continue
            state["processed"] += 1
            dropped = state["received"] - state["processed"] - (1 if latest else 0)
            try:
                payload = await asyncio.to_thread(process, data, state["processed"], max(0, dropped))
            except ValueError as exc:
                await ws.send_json({"type": "error", "message": str(exc)})
                continue
            except Exception:
                logger.exception("Live frame processing failed")
                await ws.send_json({"type": "error", "message": "Processing failed for this frame."})
                continue
            await ws.send_json(payload)

    tasks = [asyncio.create_task(receiver()), asyncio.create_task(processor())]
    try:
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
