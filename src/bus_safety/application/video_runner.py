"""Feed a sequence of frames to the whole system and collect what it alerts.

`frames` is any iterable of (image, timestamp). The real source (a video file
read by OpenCV) is an adapter written separately; here we only loop.

This is also the tool for measurement (W8/D8): run a video, get the alerts
with their times, compare with the event sheet.

Known limit: one error in one frame stops the whole run. That is on purpose
for now: a silent skip would hide a bug in the measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.domain.models import Alert


@dataclass(frozen=True)
class RunResult:
    frames: int
    alerts: tuple[Alert, ...]


def run_frames(system: BusSafetySystem,
               frames: Iterable[tuple[Any, float]]) -> RunResult:
    count = 0
    alerts: list[Alert] = []
    for image, timestamp in frames:
        count += 1
        alerts.extend(system.process(image, timestamp))
    return RunResult(frames=count, alerts=tuple(alerts))
