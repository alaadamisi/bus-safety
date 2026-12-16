from bus_safety.application.ports import AlertSink, DoorSignal, PoseDetector, VehicleTracker
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import PoseFrame, VehicleFrame


class FakePose:
    def detect(self, image, timestamp):
        return PoseFrame(timestamp=timestamp)


class FakeTracker:
    def track(self, image, timestamp):
        return VehicleFrame(timestamp=timestamp)


class FakeDoor:
    def state(self):
        return DoorState.OPEN


class FakeSink:
    def __init__(self):
        self.alerts = []

    def emit(self, alert):
        self.alerts.append(alert)


def test_fakes_satisfy_the_ports():
    assert isinstance(FakePose(), PoseDetector)
    assert isinstance(FakeTracker(), VehicleTracker)
    assert isinstance(FakeDoor(), DoorSignal)
    assert isinstance(FakeSink(), AlertSink)


def test_object_missing_a_method_does_not_satisfy_port():
    class Broken:
        pass

    assert not isinstance(Broken(), PoseDetector)
    assert not isinstance(Broken(), AlertSink)


def test_fake_pose_detector_returns_a_pose_frame():
    assert FakePose().detect(image=None, timestamp=2.5).timestamp == 2.5
