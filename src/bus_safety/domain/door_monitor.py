"""D2 - When should the door be monitored? (domain rule, pure Python)

- OPEN or UNKNOWN: monitor (when unsure, the safe choice is to watch).
- CLOSED: monitor only during a short grace period after it was open,
  because a student may still be getting off or a car may still be arriving.
Time is passed in by the caller.
"""
from dataclasses import dataclass
from enum import Enum


class DoorState(Enum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


@dataclass
class DoorMonitorSchedule:
    grace_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.grace_seconds < 0:
            raise ValueError("grace_seconds must be >= 0")
        self._last_open: float | None = None

    def is_active(self, state: DoorState, now: float) -> bool:
        """True = the door monitor should run on this frame."""
        if state in (DoorState.OPEN, DoorState.UNKNOWN):
            self._last_open = now
            return True
        # CLOSED
        if self._last_open is None:
            return False  # never been open: nothing to watch
        elapsed = now - self._last_open
        if elapsed < 0:
            return True  # clock went backwards: stay safe, keep watching
        return elapsed <= self.grace_seconds
