r"""Command-line test client for the running backend (no frontend needed).

    python scripts\test_client.py image  PATH_TO_IMAGE [--score 0.5] [--margin 0.2]
    python scripts\test_client.py live   PATH_TO_IMAGE [--frames 30]
    python scripts\test_client.py video  PATH_TO_VIDEO

Annotated results are saved to scripts\test_outputs\.
"""
import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

import requests
import websockets

BASE_HTTP = "http://127.0.0.1:8000"
BASE_WS = "ws://127.0.0.1:8000"
OUT = Path(__file__).resolve().parent / "test_outputs"


def save_data_url(data_url: str, name: str) -> Path:
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    path.write_bytes(base64.b64decode(data_url.split(",", 1)[1]))
    return path


def print_result(r: dict) -> None:
    s = r["statistics"]
    print(f"  total={s['total_faces']} with_mask={s['with_mask']} "
          f"without_mask={s['without_mask']} incorrect_mask={s['incorrect_mask']}  "
          f"({r['processing_time_ms']} ms)" + (f"  [{r['message']}]" if r.get("message") else ""))
    for f in r["faces"]:
        b = f["bbox"]
        print(f"    face {f['id']}: {f['label']} {f['confidence']}%  box=({b['x']},{b['y']},{b['width']},{b['height']})")


def run_image(args) -> None:
    params = {k: v for k, v in (("score_threshold", args.score), ("crop_margin", args.margin)) if v is not None}
    with open(args.path, "rb") as f:
        resp = requests.post(f"{BASE_HTTP}/api/image/predict", files={"file": f}, params=params, timeout=120)
    if resp.status_code != 200:
        raise SystemExit(f"HTTP {resp.status_code}: {resp.text}")
    data = resp.json()
    print_result(data)
    if data["annotated_image"]:
        print("  saved:", save_data_url(data["annotated_image"], "image_result.jpg"))


async def run_live(args) -> None:
    frame_bytes = Path(args.path).read_bytes()
    async with websockets.connect(f"{BASE_WS}/ws/live", max_size=None) as ws:
        times = []
        for i in range(args.frames):
            t0 = time.perf_counter()
            await ws.send(frame_bytes)
            msg = json.loads(await ws.recv())
            times.append(time.perf_counter() - t0)
            if msg["type"] == "error":
                print("  error:", msg["message"])
                continue
            if i in (0, args.frames - 1):
                print(f"frame {msg['frame_id']}:")
                print_result(msg)
        print(f"Round trip: avg {sum(times) / len(times) * 1000:.0f} ms/frame "
              f"(~{len(times) / sum(times):.1f} fps)")
        print("  saved:", save_data_url(msg["annotated_image"], "live_last_frame.jpg"))


async def run_video(args) -> None:
    with open(args.path, "rb") as f:
        resp = requests.post(f"{BASE_HTTP}/api/video/upload", files={"file": (Path(args.path).name, f)}, timeout=600)
    if resp.status_code != 200:
        raise SystemExit(f"HTTP {resp.status_code}: {resp.text}")
    info = resp.json()
    print(f"Uploaded: {info['width']}x{info['height']} @ {info['fps']} fps, {info['frame_count']} frames")
    count = 0
    async with websockets.connect(f"{BASE_WS}{info['stream_url']}", max_size=None) as ws:
        async for raw in ws:
            msg = json.loads(raw)
            if msg["type"] == "info":
                print(f"Streaming: every {msg['frame_stride']} frame(s) -> {msg['output_fps']} fps output")
            elif msg["type"] == "frame":
                count += 1
                if count % 15 == 1:
                    print(f"frame {msg['frame_index']} (t={msg['timestamp_seconds']}s, "
                          f"{(msg['progress'] or 0) * 100:.0f}%):")
                    print_result(msg)
                    save_data_url(msg["annotated_image"], f"video_frame_{msg['frame_index']:06d}.jpg")
            elif msg["type"] == "end":
                print(f"Done: {msg['processed_frames']} processed, {msg['skipped_frames']} skipped")
            elif msg["type"] == "error":
                print("Error:", msg["message"])
    print(f"Sample frames saved in {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["image", "live", "video"])
    parser.add_argument("path")
    parser.add_argument("--score", type=float, default=None, help="YuNet score threshold (image mode)")
    parser.add_argument("--margin", type=float, default=None, help="crop margin (image mode)")
    parser.add_argument("--frames", type=int, default=30, help="number of frames to send (live mode)")
    args = parser.parse_args()
    if args.mode == "image":
        run_image(args)
    elif args.mode == "live":
        asyncio.run(run_live(args))
    else:
        asyncio.run(run_video(args))
