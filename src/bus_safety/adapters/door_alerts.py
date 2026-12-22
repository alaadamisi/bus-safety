"""D7: what the driver sees and hears for a door alert."""
from __future__ import annotations

import threading
from typing import Callable

from bus_safety.domain.models import Alert, AlertLevel

GRAY, YELLOW, RED = (128, 128, 128), (0, 255, 255), (0, 0, 255)  # BGR
HOLD_SECONDS = 3.0  # how long a message and its colour stay on screen


def beep(level: AlertLevel) -> None:
    """Windows beep in the background, so the video does not freeze."""
    try:
        import winsound
    except ImportError:  # not Windows
        print("\a", end="", flush=True)
        return
    freq, ms = (1500, 700) if level is AlertLevel.CRITICAL else (900, 300)
    threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()


class ScreenSoundSink:
    """Implements AlertSink: remembers recent alerts and plays a sound."""

    def __init__(self, play: Callable[[AlertLevel], None] = beep,
                 hold_seconds: float = HOLD_SECONDS) -> None:
        self._play = play
        self._hold = hold_seconds
        self._recent: dict[str, Alert] = {}

    def emit(self, alert: Alert) -> None:
        self._recent[alert.key] = alert
        self._play(alert.level)

    def active(self, now: float) -> list[Alert]:
        return [a for a in self._recent.values() if now - a.timestamp <= self._hold]

    def colour(self, track_id: int, now: float) -> tuple[int, int, int]:
        alert = self._recent.get(f"vehicle-{track_id}")
        if alert is None or now - alert.timestamp > self._hold:
            return GRAY
        return RED if alert.level is AlertLevel.CRITICAL else YELLOW
