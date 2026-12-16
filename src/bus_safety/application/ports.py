"""Ports: what the outside world must offer. Adapters implement these.

The application layer talks ONLY to these interfaces, never to YOLO, OpenCV or
a speaker directly. That is what lets us test the whole cycle with fakes, and
swap a model or a camera without touching the rules.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import Alert, PoseFrame, VehicleFrame


@runtime_checkable
class PoseDetector(Protocol):
    def detect(self, image: Any, timestamp: float) -> PoseFrame: ...


@runtime_checkable
class VehicleTracker(Protocol):
    def track(self, image: Any, timestamp: float) -> VehicleFrame: ...


@runtime_checkable
class DoorSignal(Protocol):
    """Button on the laptop now, real sensor later. Same interface."""
    def state(self) -> DoorState: ...


@runtime_checkable
class AlertSink(Protocol):
    """Screen message and sound."""
    def emit(self, alert: Alert) -> None: ...
