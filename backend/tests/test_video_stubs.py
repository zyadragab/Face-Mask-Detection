"""Video upload + streaming (stand-in detector + classifier; real OpenCV video decoding)."""
import os
import time

import cv2
import numpy as np
import pytest

from app.core.types import Detection


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    for i in range(60):
        frame = np.full((240, 320, 3), 150, np.uint8)
        cv2.putText(frame, str(i), (100, 120), 0, 2, (0, 0, 0), 3)
        writer.write(frame)
    writer.release()
    return path


def upload(client, path, name="clip.avi"):
    return client.post("/api/video/upload", files={"file": (name, path.read_bytes())})


def stream(client, url):
    msgs = []
    with client.websocket_connect(url) as ws:
        while True:
            m = ws.receive_json(); msgs.append(m)
            if m["type"] in ("end", "error"):
                return msgs


def test_upload_returns_metadata(client, video_file):
    r = upload(client, video_file); d = r.json()
    assert r.status_code == 200 and d["frame_count"] == 60 and d["fps"] == 30 and d["width"] == 320
    assert d["stream_url"] == f"/ws/video/{d['video_id']}"


def test_stream_is_continuous_with_per_frame_statistics(client, video_file, detector):
    d = upload(client, video_file).json()
    # faces change from frame to frame: the statistics must follow, never accumulate
    state = {"n": 0}
    original = detector.detect
    def varying(frame, thr=None):
        state["n"] += 1
        count = state["n"] % 4
        return [Detection(20 + 70 * i, 40, 50, 60, 0.9) for i in range(count)]
    detector.detect = varying
    t0 = time.time(); msgs = stream(client, d["stream_url"]); elapsed = time.time() - t0
    frames = [m for m in msgs if m["type"] == "frame"]
    assert msgs[0]["type"] == "info" and msgs[0]["frame_stride"] == 2 and msgs[-1]["type"] == "end"
    assert len(frames) >= 25
    assert [f["statistics"]["total_faces"] for f in frames[:8]] == [1, 2, 3, 0, 1, 2, 3, 0]
    assert all(f["statistics"]["total_faces"] == len(f["faces"]) for f in frames)
    idx = [f["frame_index"] for f in frames]
    assert idx == sorted(idx) and idx[:3] == [0, 2, 4]
    assert all(f["annotated_image"].startswith("data:image/jpeg") for f in frames)
    assert 1.5 < elapsed < 4.0          # played at the video's own speed (2 s clip)
    assert msgs[-1]["processed_frames"] == len(frames)


def test_slow_processing_skips_frames_instead_of_falling_behind(client, video_file, detector):
    d = upload(client, video_file).json()
    original = detector.detect
    def slow(frame, thr=None):
        time.sleep(0.25)                # far slower than 15 fps
        return original(frame, thr)
    detector.detect = slow
    msgs = stream(client, d["stream_url"])
    frames = [m for m in msgs if m["type"] == "frame"]
    assert len(frames) < 30 and msgs[-1]["skipped_frames"] > 30
    assert frames[-1]["frame_index"] >= 40      # reached the end of the video, did not lag


def test_unknown_or_malformed_video_id(client):
    for vid in ("0" * 32, "not-a-valid-id"):
        msgs = stream(client, f"/ws/video/{vid}")
        assert msgs[-1]["type"] == "error"


def test_unsupported_extension_is_415(client):
    assert client.post("/api/video/upload", files={"file": ("x.exe", b"x")}).status_code == 415


def test_corrupt_video_is_400_and_leaves_no_file(client, settings):
    r = client.post("/api/video/upload", files={"file": ("x.mp4", b"not a video at all")})
    assert r.status_code == 400
    assert list(settings.video_temp_dir.glob("*")) == []


def test_too_large_video_is_413_and_leaves_no_file(client, settings):
    r = client.post("/api/video/upload", files={"file": ("x.mp4", b"0" * (5 * 1024 * 1024 + 10))})
    assert r.status_code == 413 and list(settings.video_temp_dir.glob("*")) == []


def test_delete_video(client, video_file, settings):
    d = upload(client, video_file).json()
    assert client.delete(f"/api/video/{d['video_id']}").status_code == 204
    assert client.delete(f"/api/video/{d['video_id']}").status_code == 404
    assert list(settings.video_temp_dir.glob("*")) == []


def test_old_uploads_are_cleaned_up(client, video_file, settings):
    old = upload(client, video_file).json()
    path = next(settings.video_temp_dir.glob(f"{old['video_id']}.*"))
    ancient = time.time() - (settings.video_ttl_minutes + 5) * 60
    os.utime(path, (ancient, ancient))
    new = upload(client, video_file).json()          # any new upload triggers the cleanup
    remaining = {p.stem for p in settings.video_temp_dir.glob("*")}
    assert old["video_id"] not in remaining and new["video_id"] in remaining


def test_capture_is_released_after_completion_and_after_client_disconnect(client, video_file, monkeypatch):
    counts = {"open": 0, "release": 0}
    real_capture = cv2.VideoCapture

    class Counting:                       # wrapper (cv2.VideoCapture cannot be subclassed safely)
        def __init__(self, *a, **k):
            self._cap = real_capture(*a, **k)
            counts["open"] += 1
        def release(self):
            counts["release"] += 1
            self._cap.release()
        def __getattr__(self, name):
            return getattr(self._cap, name)
    monkeypatch.setattr(cv2, "VideoCapture", Counting)
    d = upload(client, video_file).json()
    stream(client, d["stream_url"])                  # runs to the end
    with client.websocket_connect(d["stream_url"]) as ws:   # cancelled early by the client
        ws.receive_json(); ws.receive_json()
    deadline = time.time() + 5
    while counts["open"] != counts["release"] and time.time() < deadline:
        time.sleep(0.1)
    assert counts["open"] == counts["release"] and counts["open"] >= 4
