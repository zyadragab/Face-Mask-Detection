"""Small data types shared by the detector, classifier and pipeline."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """One detected face, in pixel coordinates of the image that was given to the detector."""
    x: float
    y: float
    w: float
    h: float
    score: float


@dataclass(frozen=True)
class Prediction:
    """FaceMaskCNN output for one face crop."""
    class_index: int
    probabilities: tuple[float, ...]   # softmax, ordered by class index, sums to 1
