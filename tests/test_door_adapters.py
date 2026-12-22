from pathlib import Path
from types import SimpleNamespace

from bus_safety.adapters.door_alerts import GRAY, RED, ScreenSoundSink
from bus_safety.adapters.door_button import ButtonDoorSignal
from bus_safety.adapters.door_config import load_door_config
from bus_safety.adapters.yolo_vehicle_tracker import YoloVehicleTracker
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import Alert, AlertLevel, AlertSource


def column(values):
    return SimpleNamespace(tolist=lambda: values)


class FakeModel:
    def __init__(self, boxes):
        self.boxes = boxes

    def track(self, image, **options):
        return [SimpleNamespace(boxes=self.boxes, names={2: "car"})]


def test_button_toggles():
    door = ButtonDoorSignal()
    assert door.state() is DoorState.UNKNOWN
    door.toggle()
    assert door.state() is DoorState.OPEN
    door.toggle()
    assert door.state() is DoorState.CLOSED


def test_tracker_returns_vehicle_frame():
    boxes = SimpleNamespace(xyxy=column([[120, 80, 340, 260]]), id=column([7.0]),
                            conf=column([0.88]), cls=column([2.0]))
    frame = YoloVehicleTracker(FakeModel(boxes)).track("image", 1.0)
    vehicle = frame.vehicles[0]
    assert (vehicle.track_id, vehicle.kind, vehicle.box.x2) == (7, "car", 340)


def test_tracker_with_no_ids_is_empty():
    frame = YoloVehicleTracker(FakeModel(SimpleNamespace(id=None))).track("image", 1.0)
    assert frame.vehicles == ()


def test_config_file_loads():
    config = load_door_config(Path(__file__).parents[1] / "config" / "door.json")
    assert config.frame_width > 0


def test_alert_sounds_and_colour_expires():
    played = []
    sink = ScreenSoundSink(play=played.append, hold_seconds=3.0)
    sink.emit(Alert(AlertSource.DOOR, AlertLevel.CRITICAL, "vehicle-7", "x", 1.0))
    assert played == [AlertLevel.CRITICAL]
    assert sink.colour(7, 2.0) == RED
    assert sink.colour(7, 5.0) == GRAY
