"""D1: the door button on the laptop (stands in for a real door sensor)."""
from __future__ import annotations

from bus_safety.domain.door_monitor import DoorState


class ButtonDoorSignal:
    """Starts as UNKNOWN, so the system watches until someone says otherwise."""

    def __init__(self, initial: DoorState = DoorState.UNKNOWN) -> None:
        self._state = initial

    def toggle(self) -> None:
        """One press: OPEN -> CLOSED, anything else -> OPEN."""
        self._state = DoorState.CLOSED if self._state is DoorState.OPEN else DoorState.OPEN

    def state(self) -> DoorState:
        return self._state
