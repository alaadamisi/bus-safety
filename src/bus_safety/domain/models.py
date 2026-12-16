"""The contract: the data shapes that flow between camera, model and rules.

Everything here is a plain, immutable value (frozen dataclass) that checks
itself on creation. Bad data fails loudly at the border instead of silently
corrupting a safety decision later. No numpy, no OpenCV, no YOLO here.
Coordinates are in pixels of the camera image; (0, 0) is the top-left corner.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    confidence: float  # 0.0 .. 1.0, how sure the model is

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class PersonPose:
    """Key points of one person. A missing point is None (not seen)."""
    person_id: int | None = None
    head: Point | None = None
    left_hand: Point | None = None
    right_hand: Point | None = None


@dataclass(frozen=True)
class PoseFrame:
    """Everything the pose model saw in ONE camera frame."""
    timestamp: float  # seconds
    persons: tuple[PersonPose, ...] = ()

    def __post_init__(self) -> None:
        if self.timestamp < 0:
            raise ValueError("timestamp must be >= 0")


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("box must have x2 > x1 and y2 > y1")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass(frozen=True)
class VehicleDetection:
    """One tracked vehicle. track_id stays the same for the same vehicle across frames."""
    track_id: int
    box: BoundingBox
    confidence: float
    kind: str = "vehicle"  # car, truck, motorcycle...

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class VehicleFrame:
    timestamp: float
    vehicles: tuple[VehicleDetection, ...] = ()

    def __post_init__(self) -> None:
        if self.timestamp < 0:
            raise ValueError("timestamp must be >= 0")


class AlertSource(Enum):
    WINDOW = "window"
    DOOR = "door"


class AlertLevel(Enum):
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Alert:
    """What the rules hand to the screen/sound. `key` says what it is about (e.g. 'w1')."""
    source: AlertSource
    level: AlertLevel
    key: str
    message: str
    timestamp: float

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("key must not be empty")
        if not self.message:
            raise ValueError("message must not be empty")
