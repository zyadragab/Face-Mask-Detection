"""Draws colored bounding boxes, class labels and confidence on a frame."""
from __future__ import annotations

import cv2
import numpy as np

# Class name -> (display label, BGR color for OpenCV, hex color for the frontend,
#                BGR text color, statistics key)
CLASS_STYLE = {
    "with_mask":             ("With Mask",             (0, 200, 0),   "#00C800", (0, 0, 0),       "with_mask"),
    "without_mask":          ("Without Mask",          (0, 0, 230),   "#E60000", (255, 255, 255), "without_mask"),
    "mask_weared_incorrect": ("Mask Worn Incorrectly", (0, 140, 255), "#FF8C00", (0, 0, 0),       "incorrect_mask"),
}


def draw_faces(frame: np.ndarray, faces: list) -> np.ndarray:
    """Return a copy of `frame` with one colored box and label per face (FaceResult objects)."""
    out = frame.copy()
    h, w = out.shape[:2]
    thickness = max(2, round(min(h, w) / 300))
    font_scale = max(0.45, min(h, w) / 1100)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for face in faces:
        label, color, _, text_color, _ = CLASS_STYLE[face.class_name]
        x1, y1 = face.x, face.y
        x2, y2 = face.x + face.width, face.y + face.height
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        text = f"{label} {face.confidence:.1f}%"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
        box_w, box_h = tw + 8, th + baseline + 6
        lx = min(max(0, x1), max(0, w - box_w))
        ly = y1 - box_h                       # above the box if there is room, else inside it
        if ly < 0:
            ly = y1
        cv2.rectangle(out, (lx, ly), (lx + box_w, ly + box_h), color, -1)
        cv2.putText(out, text, (lx + 4, ly + th + 3), font, font_scale, text_color, 1, cv2.LINE_AA)
    return out
