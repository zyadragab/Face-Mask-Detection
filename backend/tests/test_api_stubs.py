"""HTTP API (stand-in detector + classifier)."""
import base64

import cv2
import numpy as np

from .conftest import jpeg


def post_image(client, data, name="a.jpg", **params):
    return client.post("/api/image/predict", params=params, files={"file": (name, data, "image/jpeg")})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["classes"] == {"with_mask": 0, "without_mask": 1,
                                                            "mask_weared_incorrect": 2}
    assert body["opencv_version"] and body["crop_square"] is False


def test_image_multiple_faces_labels_stats_and_colors(client, scene):
    r = post_image(client, jpeg(scene))
    assert r.status_code == 200
    d = r.json()
    assert d["statistics"] == {"total_faces": 3, "with_mask": 1, "without_mask": 1, "incorrect_mask": 1}
    assert [f["label"] for f in d["faces"]] == ["With Mask", "Without Mask", "Mask Worn Incorrectly"]
    assert [f["color"] for f in d["faces"]] == ["#00C800", "#E60000", "#FF8C00"]
    assert all(set(f) >= {"id", "bbox", "class_index", "class_name", "label", "confidence",
                          "probabilities", "detection_score", "color"} for f in d["faces"])
    assert set(d["timings_ms"]) >= {"detect", "crop_preprocess", "classify", "annotate", "encode"}
    img = cv2.imdecode(np.frombuffer(base64.b64decode(d["annotated_image"].split(",")[1]), np.uint8), 1)
    assert img.shape[:2] == (480, 640)
    # the border pixel of each box has the class color (BGR): green, red, orange
    def border(f): b = f["bbox"]; return [int(v) for v in img[b["y"] + b["height"] // 2, b["x"] + 1]]
    green, red, orange = (border(f) for f in d["faces"])
    assert green[1] > 150 > green[2] and red[2] > 150 > red[1] and orange[2] > 200 and 100 < orange[1] < 180


def test_image_boxes_stay_inside_the_image(client, scene):
    for f in post_image(client, jpeg(scene)).json()["faces"]:
        b = f["bbox"]
        assert b["x"] >= 0 and b["y"] >= 0 and b["x"] + b["width"] <= 640 and b["y"] + b["height"] <= 480


def test_image_no_face(client, black):
    r = post_image(client, jpeg(black))
    d = r.json()
    assert r.status_code == 200 and d["faces"] == [] and d["message"] == "No face detected"
    assert d["statistics"]["total_faces"] == 0 and d["annotated_image"]


def test_image_return_image_false(client, scene):
    assert post_image(client, jpeg(scene), return_image="false").json()["annotated_image"] is None


def test_image_invalid_file_is_400(client):
    r = post_image(client, b"this is not an image")
    assert r.status_code == 400 and "detail" in r.json()


def test_image_empty_file_is_400(client):
    assert post_image(client, b"").status_code == 400


def test_image_too_large_is_413(client):
    assert post_image(client, b"0" * (1024 * 1024 + 10)).status_code == 413


def test_image_missing_file_is_422(client):
    assert client.post("/api/image/predict").status_code == 422


def test_image_bad_parameters_are_422(client, scene):
    assert post_image(client, jpeg(scene), score_threshold=2).status_code == 422
    assert post_image(client, jpeg(scene), crop_margin=-1).status_code == 422


def test_png_and_unusual_sizes(client):
    tiny = np.full((20, 20, 3), 200, np.uint8)
    ok, buf = cv2.imencode(".png", tiny)
    assert post_image(client, buf.tobytes(), name="a.png").status_code == 200


def test_cors_allows_localhost_dev_servers_only(client):
    ok = client.options("/api/image/predict", headers={"Origin": "http://localhost:5173",
                                                       "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/api/image/predict", headers={"Origin": "http://evil.example",
                                                        "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_docs_page_is_available(client):
    assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200
