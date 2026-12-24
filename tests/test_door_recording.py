"""The door cycle on vehicle boxes RECORDED from a real door video (1942).

The model does not run here. test_media/boxes_door_1942.csv holds what the real
model saw in that video (scripts/run_door_video.py --boxes); the door was open
the whole time those boxes were recorded. The real rules then decide.

Why this test exists: before the 10 second limit on WARNING this recording gave
four warnings, all for vehicles more than 30 seconds away.
"""
import csv
from pathlib import Path

from bus_safety.adapters.door_config import load_door_config
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import BoundingBox, VehicleDetection, VehicleFrame

ROOT = Path(__file__).resolve().parents[1]


class OpenDoor:
    def state(self):
        return DoorState.OPEN


class RecordedTracker:
    """Gives back the recorded boxes of the asked time."""

    def __init__(self, path):
        self.frames = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                box = BoundingBox(*(float(row[k]) for k in ("x1", "y1", "x2", "y2")))
                self.frames.setdefault(float(row["t"]), []).append(
                    VehicleDetection(int(row["id"]), box, float(row["conf"]), row["kind"]))

    def track(self, image, timestamp):
        return VehicleFrame(timestamp, tuple(self.frames[timestamp]))


class ListSink:
    def __init__(self):
        self.alerts = []

    def emit(self, alert):
        self.alerts.append(alert)


def test_vehicles_far_away_in_time_do_not_disturb_the_driver():
    config = load_door_config(ROOT / "config" / "door.json")
    tracker = RecordedTracker(ROOT / "test_media" / "boxes_door_1942.csv")
    sink = ListSink()
    monitor = DoorMonitor(tracker, OpenDoor(), sink, config.zone, config.door_point)

    for timestamp in sorted(tracker.frames):
        monitor.process(None, timestamp)

    assert len(tracker.frames) > 100          # the recording was really read
    assert sink.alerts == []
