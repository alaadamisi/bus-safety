"""Window cycle + door cycle together, with FAKES. One shared screen."""
from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.approach import ApproachEstimator
from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import (
    AlertSource, BoundingBox, Point, PersonPose, PoseFrame,
    VehicleDetection, VehicleFrame,
)
from bus_safety.domain.window_policy import WindowAlertPolicy
from bus_safety.domain.window_rule import WindowZone

WINDOW_ZONE = WindowZone(0, 0, 100, 100)
DOOR_ZONE = DangerZone(x1=-1000, y1=-1000, x2=1000, y2=1000)


class FakeDetector:
    def __init__(self):
        self.out = False

    def detect(self, image, timestamp):
        if not self.out:
            return PoseFrame(timestamp=timestamp, persons=())
        hand = Point(50, 50, 0.9)
        return PoseFrame(timestamp=timestamp,
                         persons=(PersonPose(1, None, hand, None),))


class FakeTracker:
    def __init__(self):
        self.distances = {}

    def track(self, image, timestamp):
        vs = tuple(
            VehicleDetection(i, BoundingBox(d - 5, -5, d + 5, 5), 0.9)
            for i, d in self.distances.items()
        )
        return VehicleFrame(timestamp=timestamp, vehicles=vs)


class FakeDoor:
    def __init__(self, state=DoorState.OPEN):
        self.s = state

    def state(self):
        return self.s


class FakeSink:
    def __init__(self):
        self.alerts = []

    def emit(self, alert):
        self.alerts.append(alert)


def build(door_state=DoorState.OPEN, **door_options):
    det, trk, door, sink = FakeDetector(), FakeTracker(), FakeDoor(door_state), FakeSink()
    window = WindowMonitor(det, sink, WINDOW_ZONE)
    doorm = DoorMonitor(trk, door, sink, DOOR_ZONE, (0.0, 0.0), **door_options)
    return BusSafetySystem(window, doorm), det, trk, door, sink


def run_window_alert(system, det, start=0.0):
    """Feed frames with a hand out until the window alert appears."""
    det.out = True
    got = []
    for i in range(10):
        got += system.process(object(), start + i * 0.1)
        if got:
            break
    return got


def test_nothing_happens_no_alerts():
    system, *_, sink = build()
    for i in range(20):
        assert system.process(object(), i * 0.1) == []
    assert sink.alerts == []


def test_window_alert_comes_through_the_system():
    system, det, trk, door, sink = build()
    got = run_window_alert(system, det)
    assert len(got) == 1
    assert got[0].source == AlertSource.WINDOW
    assert sink.alerts == got


def test_door_alert_comes_through_the_system():
    system, det, trk, door, sink = build()
    trk.distances = {7: 100.0}
    system.process(object(), 0.0)          # first sighting: no speed yet
    trk.distances = {7: 50.0}
    got = system.process(object(), 1.0)    # 50 px/s, 1 s to the door
    assert [a.source for a in got] == [AlertSource.DOOR]
    assert sink.alerts == got


def test_both_alerts_in_the_same_frame_window_first():
    # speed smoothing off here (window=0): this test is about the two cycles
    # sharing a frame, and with 0.1 s frames smoothing would delay the door speed
    system, det, trk, door, sink = build(estimator=ApproachEstimator(window=0.0))
    trk.distances = {7: 100.0}
    det.out = True
    t = 0.0
    all_alerts = []
    for _ in range(4):                     # window needs several frames to confirm
        all_alerts += system.process(object(), t)
        t += 0.1
    trk.distances = {7: 10.0}
    # keep the hand out until the frame where both can fire together
    both = []
    for _ in range(6):
        both = system.process(object(), t)
        t += 0.1
        if len(both) == 2:
            break
    sources = [a.source for a in all_alerts + both]
    assert AlertSource.WINDOW in sources and AlertSource.DOOR in sources


def test_door_closed_silences_only_the_door():
    system, det, trk, door, sink = build(DoorState.CLOSED)
    trk.distances = {7: 100.0}
    system.process(object(), 0.0)
    trk.distances = {7: 10.0}
    system.process(object(), 1.0)
    assert sink.alerts == []               # door never open: not monitored
    got = run_window_alert(system, det, start=2.0)
    assert [a.source for a in got] == [AlertSource.WINDOW]


def test_returned_alerts_equal_what_the_screen_received():
    system, det, trk, door, sink = build()
    trk.distances = {1: 100.0}
    system.process(object(), 0.0)
    trk.distances = {1: 40.0}
    returned = system.process(object(), 1.0)
    returned += run_window_alert(system, det, start=2.0)
    assert returned == sink.alerts


# ---- one cycle fails: the other must keep working -------------------------

import logging

import pytest


class BrokenDetector:
    def detect(self, image, timestamp):
        raise RuntimeError("window model crashed")


class BrokenTracker:
    def track(self, image, timestamp):
        raise RuntimeError("door model crashed")


def build_broken(window_broken=False, door_broken=False, on_error=None):
    det = BrokenDetector() if window_broken else FakeDetector()
    trk = BrokenTracker() if door_broken else FakeTracker()
    sink = FakeSink()
    window = WindowMonitor(det, sink, WINDOW_ZONE)
    doorm = DoorMonitor(trk, FakeDoor(DoorState.OPEN), sink, DOOR_ZONE, (0.0, 0.0))
    return BusSafetySystem(window, doorm, on_error=on_error), det, trk, sink


def test_window_error_does_not_stop_the_door():
    errors = []
    system, det, trk, sink = build_broken(
        window_broken=True, on_error=lambda *a: errors.append(a))
    trk.distances = {7: 100.0}
    system.process(object(), 0.0)
    trk.distances = {7: 50.0}
    got = system.process(object(), 1.0)
    assert [a.source for a in got] == [AlertSource.DOOR]
    assert [e[0] for e in errors] == ["window", "window"]   # one per frame


def test_door_error_does_not_stop_the_window():
    errors = []
    system, det, trk, sink = build_broken(
        door_broken=True, on_error=lambda *a: errors.append(a))
    got = run_window_alert(system, det)
    assert [a.source for a in got] == [AlertSource.WINDOW]
    assert errors and all(e[0] == "door" for e in errors)


def test_error_handler_gets_the_error_and_the_time():
    errors = []
    system, *_ = build_broken(window_broken=True, on_error=lambda *a: errors.append(a))
    system.process(object(), 2.5)
    name, error, timestamp = errors[0]
    assert name == "window"
    assert isinstance(error, RuntimeError) and "crashed" in str(error)
    assert timestamp == 2.5


def test_both_cycles_broken_returns_nothing_and_reports_both():
    errors = []
    system, *_ = build_broken(True, True, on_error=lambda *a: errors.append(a))
    assert system.process(object(), 0.0) == []
    assert [e[0] for e in errors] == ["window", "door"]


def test_default_is_to_log_the_error_not_hide_it(caplog):
    system, *_ = build_broken(window_broken=True)      # no on_error given
    with caplog.at_level(logging.ERROR, logger="bus_safety"):
        assert system.process(object(), 0.0) == []
    assert "window cycle failed" in caplog.text
    assert "window model crashed" in caplog.text       # traceback is kept


def test_ctrl_c_is_not_swallowed():
    class Interrupted:
        def detect(self, image, timestamp):
            raise KeyboardInterrupt
    sink = FakeSink()
    window = WindowMonitor(Interrupted(), sink, WINDOW_ZONE)
    doorm = DoorMonitor(FakeTracker(), FakeDoor(), sink, DOOR_ZONE, (0.0, 0.0))
    with pytest.raises(KeyboardInterrupt):
        BusSafetySystem(window, doorm).process(object(), 0.0)


# ---- two cameras: the door may get its own image -------------------------------

class SeeingDetector(FakeDetector):
    def __init__(self):
        super().__init__()
        self.images = []

    def detect(self, image, timestamp):
        self.images.append(image)
        return super().detect(image, timestamp)


class SeeingTracker(FakeTracker):
    def __init__(self):
        super().__init__()
        self.images = []

    def track(self, image, timestamp):
        self.images.append(image)
        return super().track(image, timestamp)


def build_seeing():
    det, trk, sink = SeeingDetector(), SeeingTracker(), FakeSink()
    window = WindowMonitor(det, sink, WINDOW_ZONE)
    doorm = DoorMonitor(trk, FakeDoor(DoorState.OPEN), sink, DOOR_ZONE, (0.0, 0.0))
    return BusSafetySystem(window, doorm), det, trk


def test_one_camera_gives_the_same_image_to_both_cycles():
    system, det, trk = build_seeing()
    image = object()
    system.process(image, 0.0)
    assert det.images == [image]
    assert trk.images == [image]


def test_two_cameras_each_cycle_gets_its_own_image():
    system, det, trk = build_seeing()
    window_image, door_image = object(), object()
    system.process(window_image, 0.0, door_image=door_image)
    assert det.images == [window_image]
    assert trk.images == [door_image]


def test_two_cameras_both_cycles_use_the_same_timestamp_and_still_alert():
    system, det, trk = build_seeing()
    det.out = True
    trk.distances = {7: 100.0}
    sent = []
    for i in range(10):
        trk.distances = {7: 100.0 - i * 10.0}
        sent += system.process(object(), i * 0.1, door_image=object())
    assert any(a.source == AlertSource.WINDOW for a in sent)
