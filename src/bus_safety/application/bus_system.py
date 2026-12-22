"""The whole bus system: the window cycle AND the door cycle, one frame at a time.

This is the integration point (22 Dec). It adds no rule of its own: it only
hands the frame to both cycles and collects the alerts.

One camera: ``process(image, timestamp)`` gives the same image to both cycles.
Two cameras: ``process(image, timestamp, door_image=other)`` gives the window
the first image and the door the second. Both images must belong to the same
instant (the caller's job: this class does not check it), and both cycles use
the same ``timestamp``.

Error isolation: if one cycle raises an error, the other cycle still runs on
the same frame. The error is NOT hidden: it goes to ``on_error`` (default: the
"bus_safety" logger, with the traceback). Only ``Exception`` is caught, so
Ctrl+C still stops the program.

Known limit: after an error, the failed cycle keeps whatever state it had. It
is tried again on the next frame, and nothing here repairs its memory.
A cycle that fails on every frame is silent for the whole run: only the log
shows it. The caller decides what to do (stop, warn the driver).
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.models import Alert

log = logging.getLogger("bus_safety")

# (which cycle: "window" or "door", the error, the frame's timestamp)
ErrorHandler = Callable[[str, Exception, float], None]


def _log_error(name: str, error: Exception, timestamp: float) -> None:
    log.error("%s cycle failed at t=%.2fs", name, timestamp, exc_info=error)


class BusSafetySystem:
    def __init__(self, window: WindowMonitor, door: DoorMonitor,
                 on_error: ErrorHandler | None = None) -> None:
        self._window = window
        self._door = door
        self._on_error = on_error or _log_error

    def process(self, image: Any, timestamp: float,
                door_image: Any = None) -> list[Alert]:
        """Handle one frame. Returns every alert sent (window first, then door).

        door_image: the door camera's image, if the door has its own camera.
        None (the default) means the door uses ``image`` too.
        """
        sent: list[Alert] = []
        try:
            window_alert = self._window.process(image, timestamp)
            if window_alert is not None:
                sent.append(window_alert)
        except Exception as error:
            self._on_error("window", error, timestamp)
        try:
            sent.extend(self._door.process(
                image if door_image is None else door_image, timestamp))
        except Exception as error:
            self._on_error("door", error, timestamp)
        return sent
