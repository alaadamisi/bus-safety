"""D5 (part 1): time to collision (TTC) of ONE vehicle.

TTC = distance / closing speed: how many seconds until the vehicle reaches
the door point if it keeps coming at the same speed.

Units are whatever the caller uses, as long as they match (pixels and
pixels per second, or metres and metres per second). The system works in
image pixels, so TTC here is ROUGH: perspective makes the same pixel
distance mean different real distances. To be measured on real videos.
"""
from __future__ import annotations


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
