"""Live camera WebSocket protocol (stand-in detector + classifier)."""
import base64

import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from .conftest import jpeg


def test_frame_roundtrip_and_json_structure(client, scene):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(jpeg(scene))
        m = ws.receive_json()
    assert m["type"] == "frame" and m["frame_id"] == 1 and m["dropped_frames"] == 0
    assert m["statistics"] == {"total_faces": 3, "with_mask": 1, "without_mask": 1, "incorrect_mask": 1}
    assert len(m["faces"]) == 3 and m["annotated_image"].startswith("data:image/jpeg;base64,")
    assert set(m) >= {"message", "frame_width", "frame_height", "processing_time_ms", "timings_ms"}


def test_png_frame_and_text_frames(client, scene):
    import cv2
    png = cv2.imencode(".png", scene)[1].tobytes()
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(png); assert ws.receive_json()["type"] == "frame"
        ws.send_text(base64.b64encode(jpeg(scene)).decode()); assert ws.receive_json()["type"] == "frame"
        ws.send_text("data:image/jpeg;base64," + base64.b64encode(jpeg(scene)).decode())
        assert ws.receive_json()["type"] == "frame"


def test_bad_frame_returns_error_and_connection_survives(client, scene):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(b"garbage"); assert ws.receive_json()["type"] == "error"
        ws.send_text("%%% not base64 %%%"); assert ws.receive_json()["type"] == "error"
        ws.send_bytes(jpeg(scene)); assert ws.receive_json()["type"] == "frame"


def test_no_face_frame(client, black):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(jpeg(black)); m = ws.receive_json()
    assert m["message"] == "No face detected" and m["statistics"]["total_faces"] == 0 and m["faces"] == []


def test_statistics_are_per_frame_not_cumulative(client, scene, detector):
    from app.core.types import Detection
    with client.websocket_connect("/ws/live") as ws:
        for count in (3, 1, 0, 2):
            detector.faces = [Detection(50 + 100 * i, 50, 60, 80, 0.9) for i in range(count)]
            ws.send_bytes(jpeg(scene if count else np.zeros_like(scene) + 1)); m = ws.receive_json()
            assert m["statistics"]["total_faces"] == count


def test_large_frames_are_downscaled(client):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_bytes(jpeg(np.full((1500, 2000, 3), 200, np.uint8))); m = ws.receive_json()
    assert max(m["frame_width"], m["frame_height"]) == 960


def test_stale_frames_are_dropped_under_burst(client, scene):
    with client.websocket_connect("/ws/live") as ws:
        for _ in range(25):
            ws.send_bytes(jpeg(scene))
        n = 0
        while True:
            m = ws.receive_json(); n += 1
            if m["frame_id"] + m["dropped_frames"] >= 25 or n > 30:
                break
    assert n < 25 and m["dropped_frames"] > 0


def test_query_overrides_are_used_and_validated(client, scene, detector):
    with client.websocket_connect("/ws/live?score_threshold=0.33") as ws:
        ws.send_bytes(jpeg(scene)); ws.receive_json()
    assert detector.calls[-1] == 0.33
    with pytest.raises(WebSocketDisconnect) as e:
        with client.websocket_connect("/ws/live?score_threshold=5"):
            pass
    assert e.value.code == 1008


def test_clean_disconnect_then_reconnect(client, scene):
    for _ in range(3):
        with client.websocket_connect("/ws/live") as ws:
            ws.send_bytes(jpeg(scene)); assert ws.receive_json()["type"] == "frame"
