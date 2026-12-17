"""Application cycle for ONE window: image in, alert (maybe) out.

Order of work for every camera frame (brief, section 5.2):
  1. the pose model finds the people            (port: PoseDetector)
  2. is a head or a hand inside the window zone? (domain: window_rule, W4)
  3. confirmed over several frames?              (domain: persistence, W5)
  4. not alerted on this window in the last 20 s (domain: cooldown, W6)
  5. send the alert to screen and sound          (port: AlertSink)

This file only ORDERS the steps. The decisions live in the domain, and the
model and the screen are reached only through ports, so the whole cycle is
tested with fakes: no camera, no YOLO, no speaker.
"""
from __future__ import annotations

from typing import Any

from bus_safety.application.ports import AlertSink, PoseDetector
from bus_safety.domain.models import Alert, AlertLevel, AlertSource
from bus_safety.domain.window_policy import WindowAlertPolicy
from bus_safety.domain.window_rule import (
    DEFAULT_MIN_CONFIDENCE,
    WindowZone,
    person_is_suspicious,
)


class WindowMonitor:
    def __init__(self, detector: PoseDetector, sink: AlertSink, zone: WindowZone,
                 window_id: str = "w1",
                 policy: WindowAlertPolicy | None = None,
                 min_confidence: float = DEFAULT_MIN_CONFIDENCE) -> None:
        self._detector = detector
        self._sink = sink
        self._zone = zone
        self._window_id = window_id
        self._policy = policy or WindowAlertPolicy()
        self._min_confidence = min_confidence

    def process(self, image: Any, timestamp: float) -> Alert | None:
        """Handle one frame. Returns the alert that was sent, or None."""
        frame = self._detector.detect(image, timestamp)
        suspicious = any(
            person_is_suspicious(person, self._zone, self._min_confidence)
            for person in frame.persons
        )
        if not self._policy.update(self._window_id, suspicious, timestamp):
            return None
        alert = Alert(
            source=AlertSource.WINDOW,
            level=AlertLevel.CRITICAL,  # brief gives no level for windows: our choice, to confirm
            key=self._window_id,
            message=f"Passenger outside window {self._window_id}",
            timestamp=timestamp,
        )
        self._sink.emit(alert)
        return alert
