"""W4: is a key point / a person outside the window?

A key point counts as "out" only if BOTH are true:
  1. the model is sure enough about it (confidence >= min_confidence), and
  2. it lies inside the window opening in the camera image.

A point the model is unsure about is ignored, never guessed: a low-confidence
point has a made-up position (see the real nose reading, conf 0.01).
Values are provisional until measured on real videos.
"""
from __future__ import annotations

from dataclasses import dataclass

from bus_safety.domain.models import PersonPose, Point

DEFAULT_MIN_CONFIDENCE = 0.5  # provisional, to be measured


@dataclass(frozen=True)
class WindowZone:
    """The window opening as a rectangle in camera-image pixels."""
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("zone must have x2 > x1 and y2 > y1")

    def contains(self, point: Point) -> bool:
        return self.x1 <= point.x <= self.x2 and self.y1 <= point.y <= self.y2


def point_is_out(point: Point | None, zone: WindowZone,
                 min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> bool:
    """True only for a point that is reliable AND inside the window opening."""
    if point is None:
        return False
    if point.confidence < min_confidence:
        return False
    return zone.contains(point)


def person_is_suspicious(person: PersonPose, zone: WindowZone,
                         min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> bool:
    """True if ANY of the head or either hand is out of the window.

    One part out is enough: the whole body does not have to be out.
    This answers for ONE frame only. Whether it lasts long enough to alert
    is decided later by the persistence filter (W5), not here.
    """
    parts = (person.head, person.left_hand, person.right_hand)
    return any(point_is_out(part, zone, min_confidence) for part in parts)
