"""The whole bus system: ONE camera frame goes to the window AND the door.

This is the integration point (22 Dec). It adds no rule of its own: it only
hands the same frame to both cycles and collects the alerts.

Known limit: the two cycles share the same image here. The brief may give the
window and the door different cameras. If so, this class takes two images
instead. That is left for when the cameras are decided.

Known limit: if one cycle raises an error, it stops the whole frame. Isolating
the two so one failure does not silence the other is a separate decision.
"""
from __future__ import annotations

from typing import Any

from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.models import Alert


class BusSafetySystem:
    def __init__(self, window: WindowMonitor, door: DoorMonitor) -> None:
        self._window = window
        self._door = door

    def process(self, image: Any, timestamp: float) -> list[Alert]:
        """Handle one frame. Returns every alert sent (window first, then door)."""
        sent: list[Alert] = []
        window_alert = self._window.process(image, timestamp)
        if window_alert is not None:
            sent.append(window_alert)
        sent.extend(self._door.process(image, timestamp))
        return sent
