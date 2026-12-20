"""Adapter: the YOLO pose model behind the PoseDetector port.

It turns what Ultralytics returns (arrays of numbers) into our own shape
(PoseFrame). Everything after this point never sees YOLO.

Key point numbers (COCO, 17 points per person): nose 0, left wrist 9,
right wrist 10. We checked them by eye on ONE photo only: confirm on more.

Known limits:
  * person_id is the person's position in this frame (0, 1, 2...). It is NOT
    stable between frames. The window rule does not need stability.
  * a point the model did not find (confidence 0) becomes None.
  * wrists stand for the hands. A hand a little past the wrist is not seen.
  * `min_person_confidence` drops people the model is not sure ARE people.
    Why: on 19 Dec the model "found" a person in a reflection on the car door,
    with a person confidence of 0.30 but key point confidences up to 0.93.
    Key point confidence alone cannot catch that. Real people in the same
    photos had 0.63 to 0.92. The 0.5 is PROVISIONAL (6 photos only): too high
    and a half-hidden person is missed, too low and reflections alert.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from bus_safety.domain.models import PersonPose, PoseFrame, Point

NOSE = 0
LEFT_WRIST = 9
RIGHT_WRIST = 10
KEYPOINTS_PER_PERSON = 17


def _point(row: Sequence[float]) -> Point | None:
    x, y, confidence = (float(v) for v in row)
    if math.isnan(x) or math.isnan(y) or math.isnan(confidence):
        return None
    if confidence <= 0.0:
        return None
    return Point(x, y, min(confidence, 1.0))


def person_from_keypoints(person_id: int, keypoints: Sequence[Sequence[float]]) -> PersonPose:
    """keypoints: 17 rows of (x, y, confidence)."""
    if len(keypoints) != KEYPOINTS_PER_PERSON:
        raise ValueError(f"expected {KEYPOINTS_PER_PERSON} key points, got {len(keypoints)}")
    return PersonPose(
        person_id=person_id,
        head=_point(keypoints[NOSE]),
        left_hand=_point(keypoints[LEFT_WRIST]),
        right_hand=_point(keypoints[RIGHT_WRIST]),
    )


class YoloPoseDetector:
    """PoseDetector backed by an Ultralytics pose model."""

    def __init__(self, model: Any = None, weights: str = "yolo11n-pose.pt",
                 imgsz: int = 640, min_person_confidence: float = 0.5,
                 device: str | None = None) -> None:
        if model is None:
            from ultralytics import YOLO  # imported here: tests do not need it
            model = YOLO(weights)
        self._model = model
        self._imgsz = imgsz
        self._min_person_confidence = min_person_confidence
        self._device = device          # None = let Ultralytics choose; "cpu" = force

    def detect(self, image: Any, timestamp: float) -> PoseFrame:
        options: dict[str, Any] = {}
        if self._device is not None:
            options["device"] = self._device
        results = self._model(image, imgsz=self._imgsz,
                              conf=self._min_person_confidence, verbose=False,
                              **options)
        keypoints = results[0].keypoints
        if keypoints is None:
            return PoseFrame(timestamp=timestamp, persons=())
        data = np.asarray(keypoints.data)          # shape (people, 17, 3)
        persons = tuple(person_from_keypoints(i, person) for i, person in enumerate(data))
        return PoseFrame(timestamp=timestamp, persons=persons)


class CachedPoseDetector:
    """Runs the model once per frame when several windows read the same frame.

    Same image object AND same timestamp -> the earlier PoseFrame is returned
    and the model is not called again. (From Samer's window work.)
    """

    def __init__(self, detector: Any) -> None:
        self._detector = detector
        self._image: Any = None
        self.last_frame: PoseFrame | None = None

    def detect(self, image: Any, timestamp: float) -> PoseFrame:
        if (self.last_frame is not None and image is self._image
                and timestamp == self.last_frame.timestamp):
            return self.last_frame
        frame = self._detector.detect(image, timestamp)
        self._image = image
        self.last_frame = frame
        return frame
