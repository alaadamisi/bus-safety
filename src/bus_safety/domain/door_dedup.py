"""D6 (part 2): one alert per vehicle per level (no repeating).

From the task brief (section 6.2, step 6): "one alert for each vehicle and
each level, so we do not annoy the driver".

The level rule (door_level.py) answers every frame. Without this memory a
vehicle that stays dangerous would alert on EVERY frame. Here we remember
which (vehicle, level) pairs were already announced.

Decision (19 Dec, Alaa): once a vehicle was announced as CRITICAL, it gets no
WARNING afterwards when it drops back. A new warning after a critical one
would confuse the driver. WARNING then CRITICAL still alerts (escalation).
"""
from __future__ import annotations

from bus_safety.domain.models import AlertLevel


class OncePerVehicleLevel:
    def __init__(self) -> None:
        self._announced: set[tuple[int, AlertLevel]] = set()

    def try_alert(self, track_id: int, level: AlertLevel | None) -> bool:
        """True only the FIRST time this vehicle reaches this level."""
        if level is None:
            return False
        key = (track_id, level)
        if level == AlertLevel.WARNING and (track_id, AlertLevel.CRITICAL) in self._announced:
            return False
        if key in self._announced:
            return False
        self._announced.add(key)
        return True

    def forget(self, track_id: int) -> None:
        """Drop a vehicle that left the picture, so the memory does not grow forever."""
        self._announced = {k for k in self._announced if k[0] != track_id}
