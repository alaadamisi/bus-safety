"""D3: read the danger zone and the door point from a settings file."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from bus_safety.domain.danger_zone import DangerZone


@dataclass(frozen=True)
class DoorConfig:
    frame_width: int                  # frames are resized to this width
    zone: DangerZone                  # pixels, after resizing
    door_point: tuple[float, float]   # pixels, after resizing
    grace_seconds: float


def load_door_config(path: str | Path) -> DoorConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return DoorConfig(
        frame_width=int(data["frame_width"]),
        zone=DangerZone(**data["danger_zone"]),
        door_point=(data["door_point"]["x"], data["door_point"]["y"]),
        grace_seconds=float(data["grace_seconds"]),
    )
