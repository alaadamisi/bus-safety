"""D5: distance, closing speed and time to collision (TTC) of vehicles.

TTC = distance / closing speed: how many seconds until the vehicle reaches
the door point if it keeps coming at the same speed.

Units are whatever the caller uses, as long as they match (pixels and
pixels per second, or metres and metres per second). The system works in
image pixels, so TTC here is ROUGH: perspective makes the same pixel
distance mean different real distances. To be measured on real videos.
"""
from __future__ import annotations

import math

from bus_safety.domain.models import BoundingBox


def time_to_collision(distance: float, closing_speed: float) -> float | None:
    """Seconds until arrival, or None if the vehicle is not coming closer.

    distance       how far the vehicle is from the door point (>= 0)
    closing_speed  how fast that distance shrinks; <= 0 means standing
                   still or moving away, so there is no collision course.
    """
    if distance < 0:
        raise ValueError("distance must be >= 0")
    if closing_speed <= 0:
        return None
    return distance / closing_speed


def distance_to_door(box: BoundingBox, door_point: tuple[float, float]) -> float:
    """Straight-line distance, in pixels, from the centre of the vehicle box to the door point."""
    cx, cy = box.center
    return math.hypot(cx - door_point[0], cy - door_point[1])


class ApproachEstimator:
    """Closing speed of each tracked vehicle, from its distance in two frames.

    closing speed = (previous distance - current distance) / elapsed time
    Positive = coming closer. Negative = moving away. 0 = not moving.
    No smoothing yet: a jumpy box can give a jumpy speed. To be measured.
    """

    def __init__(self) -> None:
        self._last: dict[int, tuple[float, float]] = {}  # track_id -> (time, distance)

    def update(self, track_id: int, timestamp: float, distance: float) -> float | None:
        """Feed one observation. Returns the closing speed, or None if it cannot be known yet.

        None for the first sighting of a vehicle (nothing to compare with),
        and when time did not move forward (cannot divide by zero or by a negative time).
        """
        previous = self._last.get(track_id)
        self._last[track_id] = (timestamp, distance)
        if previous is None:
            return None
        elapsed = timestamp - previous[0]
        if elapsed <= 0:
            return None
        return (previous[1] - distance) / elapsed

    def forget(self, track_id: int) -> None:
        """Drop a vehicle that left the picture."""
        self._last.pop(track_id, None)
