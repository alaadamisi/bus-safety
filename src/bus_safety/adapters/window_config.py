"""W2: persist calibrated rectangular strips in original image pixels."""
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from bus_safety.domain.window_rule import WindowZone


@dataclass(frozen=True)
class WindowConfig:
    width: int
    height: int
    zones: dict[str, WindowZone]

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int:
            raise ValueError("Image dimensions must be integers")
        if self.width <= 0 or self.height <= 0 or not self.zones:
            raise ValueError("Positive dimensions and at least one zone required")
        for key, zone in self.zones.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("Window ID must not be empty")
            coords = (zone.x1, zone.y1, zone.x2, zone.y2)
            if not all(isfinite(v) for v in coords):
                raise ValueError("Window coordinates must be finite")
            if not (0 <= zone.x1 < zone.x2 < self.width
                    and 0 <= zone.y1 < zone.y2 < self.height):
                raise ValueError(f"{key}: zone is outside the image")

    def check_frame(self, image):
        height, width = image.shape[:2]
        if (width, height) != (self.width, self.height):
            raise ValueError("Image size changed: recalibrate the window strips")

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"width": self.width, "height": self.height,
                "windows": {key: [z.x1, z.y1, z.x2, z.y2]
                            for key, z in self.zones.items()}}
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        zones = {key: WindowZone(*values) for key, values in data["windows"].items()}
        return cls(data["width"], data["height"], zones)


def calibrate(image, count, cv):
    """Select one strip per window on a frozen frame; Escape cancels."""
    if count < 1:
        raise ValueError("Select at least one window")
    h, w = image.shape[:2]
    zones = {}
    for n in range(1, count + 1):
        name = f"Select strip w{n} (Enter confirms, Esc cancels)"
        try:
            cv.namedWindow(name, cv.WINDOW_NORMAL)
            x, y, width, height = map(int, cv.selectROI(name, image, False, False))
        finally:
            cv.destroyWindow(name)
        if width < 2 or height < 2:
            raise RuntimeError("Calibration cancelled or strip too small")
        zones[f"w{n}"] = WindowZone(x, y, x + width - 1, y + height - 1)
    return WindowConfig(w, h, zones)
