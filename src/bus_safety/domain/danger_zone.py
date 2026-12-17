"""D3 (data only): the danger zone in front of the door, as a rectangle.

A vehicle is "inside the zone" when the CENTRE of its box is inside the
rectangle. Drawing the zone on the screen and moving it is the adapter's job.
"""
from __future__ import annotations

from dataclasses import dataclass

from bus_safety.domain.models import BoundingBox


@dataclass(frozen=True)
class DangerZone:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("zone must have x2 > x1 and y2 > y1")

    def contains(self, box: BoundingBox) -> bool:
        cx, cy = box.center
        return self.x1 <= cx <= self.x2 and self.y1 <= cy <= self.y2
