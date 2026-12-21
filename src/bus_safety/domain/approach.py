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
    """Closing speed of each tracked vehicle, measured over a short time window.

    closing speed = (distance then - distance now) / (time now - time then)
    Positive = coming closer. Negative = moving away. 0 = not moving.

    Smoothing: "then" is NOT the previous frame but the most recent sighting
    that is at least `window` seconds old. A detection box jitters by a few
    pixels from frame to frame; over one frame that looks like a fast
    movement, over half a second it hardly matters. The price: a vehicle gets
    no speed (None) during the first `window` seconds after it is first seen,
    and a real change of speed shows up about window/2 late. With frames
    further apart than `window` (slow processing) this is the old behaviour,
    previous frame against current frame.

    window = 0 switches smoothing off (previous frame, as before).
    The default 0.5 s is PROVISIONAL, to be measured on the door videos.
    """

    def __init__(self, window: float = 0.5) -> None:
        if window < 0:
            raise ValueError("window must be >= 0 seconds")
        self._window = window
        # track_id -> sightings (time, distance), oldest first, times strictly growing.
        # Only what the window needs is kept: the baseline sighting and everything after it.
        self._history: dict[int, list[tuple[float, float]]] = {}

    def update(self, track_id: int, timestamp: float, distance: float) -> float | None:
        """Feed one observation. Returns the closing speed, or None if it cannot be known yet.

        None for the first sightings of a vehicle (not yet `window` seconds of history),
        and when time did not move forward (cannot divide by zero or by a negative time);
        then the history starts again from this observation.
        """
        history = self._history.setdefault(track_id, [])
        if history and timestamp <= history[-1][0]:
            self._history[track_id] = [(timestamp, distance)]
            return None
        history.append((timestamp, distance))

        limit = timestamp - self._window
        baseline = None
        for index in range(len(history) - 2, -1, -1):   # newest old sighting first
            if history[index][0] <= limit:
                baseline = index
                break
        if baseline is None:
            return None
        del history[:baseline]                          # nothing older is needed any more
        then_time, then_distance = history[0]
        return (then_distance - distance) / (timestamp - then_time)

    def forget(self, track_id: int) -> None:
        """Drop a vehicle that left the picture."""
        self._history.pop(track_id, None)
