"""Geometry, cropping, statistics and no-face logic (stand-in detector + classifier)."""
import numpy as np
import pytest
from PIL import Image

from app.core.pipeline import FaceMaskPipeline, NO_FACE_MESSAGE
from app.core.types import Detection


def test_boxes_are_clamped_to_the_image(pipeline, detector):
    detector.faces = [Detection(-30, -20, 100, 100, 0.9),          # sticks out top-left
                      Detection(600, 440, 100, 100, 0.9)]          # sticks out bottom-right
    result = pipeline.process(np.full((480, 640, 3), 128, np.uint8))
    assert len(result.faces) == 2
    for f in result.faces:
        assert f.x >= 0 and f.y >= 0 and f.x + f.width <= 640 and f.y + f.height <= 480


def test_tiny_or_outside_boxes_are_ignored(pipeline, detector):
    detector.faces = [Detection(10, 10, 1, 1, 0.9), Detection(700, 10, 50, 50, 0.9)]
    result = pipeline.process(np.full((480, 640, 3), 128, np.uint8))
    assert result.faces == [] and result.message == NO_FACE_MESSAGE


def test_no_face_returns_message_zero_stats_and_unchanged_frame(pipeline, black):
    result = pipeline.process(black)
    assert result.faces == [] and result.message == NO_FACE_MESSAGE
    assert result.statistics == {"total_faces": 0, "with_mask": 0, "without_mask": 0, "incorrect_mask": 0}
    assert result.annotated is black


def test_statistics_and_left_to_right_order(pipeline, scene):
    result = pipeline.process(scene)
    assert [f.id for f in result.faces] == [1, 2, 3]
    assert [f.x for f in result.faces] == sorted(f.x for f in result.faces)
    assert [f.class_name for f in result.faces] == ["with_mask", "without_mask", "mask_weared_incorrect"]
    assert result.statistics == {"total_faces": 3, "with_mask": 1, "without_mask": 1, "incorrect_mask": 1}


def test_confidence_is_the_unmodified_softmax_probability(pipeline, classifier, detector, scene):
    """The ambiguous example from the field test must stay ambiguous: nothing is boosted or re-labelled."""
    detector.faces = [Detection(100, 100, 100, 120, 0.9)]
    classifier.forced = [(0.3583, 0.3554, 0.2863)]
    face = pipeline.process(scene).faces[0]
    assert face.class_name == "with_mask" and face.confidence == 35.83
    assert face.probabilities == {"with_mask": 35.83, "without_mask": 35.54, "mask_weared_incorrect": 28.63}


def test_crop_is_valid_rgb_128_and_channels_are_not_swapped(pipeline, classifier, detector):
    frame = np.zeros((300, 300, 3), np.uint8)
    frame[:, :] = (0, 0, 255)                         # pure RED in OpenCV's BGR order
    detector.faces = [Detection(100, 100, 80, 100, 0.9)]
    pipeline.process(frame)
    crop = classifier.crops[0]
    assert crop.mode == "RGB" and crop.size == (128, 128)
    assert crop.getpixel((64, 64)) == (255, 0, 0)     # must be red in RGB


@pytest.mark.parametrize("margin", [0.0, 0.15, 0.5])
def test_crop_window_math(margin):
    x1, y1, x2, y2 = FaceMaskPipeline.crop_window(1000, 1000, (400, 400, 500, 520), margin, square=False)
    assert (x2 - x1, y2 - y1) == (round(100 * (1 + 2 * margin)), round(120 * (1 + 2 * margin)))


def test_crop_window_clamps_at_image_edges():
    assert FaceMaskPipeline.crop_window(100, 100, (0, 0, 40, 40), 0.5, square=False) == (0, 0, 60, 60)


def test_square_crop_window_is_square_and_inside_the_image():
    for box in [(400, 400, 500, 520), (0, 10, 60, 90), (900, 880, 1000, 1000)]:
        x1, y1, x2, y2 = FaceMaskPipeline.crop_window(1000, 1000, box, 0.15, square=True)
        assert x2 - x1 == y2 - y1 and 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000


def test_timings_are_reported_for_every_stage(pipeline, scene):
    result = pipeline.process(scene)
    assert {"queue_wait", "detect", "crop_preprocess", "classify", "annotate"} <= set(result.timings_ms)
    assert result.processing_time_ms >= 0


def test_per_call_overrides_reach_the_detector(pipeline, detector, scene):
    pipeline.process(scene, score_threshold=0.42)
    assert detector.calls[-1] == 0.42
