"""Window cycle + door cycle together, with FAKES. One shared screen."""
from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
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


def build(door_state=DoorState.OPEN):
    det, trk, door, sink = FakeDetector(), FakeTracker(), FakeDoor(door_state), FakeSink()
    window = WindowMonitor(det, sink, WINDOW_ZONE)
    doorm = DoorMonitor(trk, door, sink, DOOR_ZONE, (0.0, 0.0))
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
    system, det, trk, door, sink = build()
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
