"""The whole window cycle with FAKE detector and FAKE screen."""
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.models import (
    Alert, AlertSource, PersonPose, Point, PoseFrame,
)
from bus_safety.domain.window_rule import WindowZone

ZONE = WindowZone(x1=100, y1=100, x2=500, y2=300)
HAND_OUT = Point(300, 200, 0.9)
HAND_IN_BUS = Point(300, 600, 0.9)


class FakeDetector:
    """Returns the same scripted people for every frame; remembers what it was asked."""
    def __init__(self, persons=()):
        self.persons = tuple(persons)
        self.calls = []

    def detect(self, image, timestamp):
        self.calls.append((image, timestamp))
        return PoseFrame(timestamp=timestamp, persons=self.persons)


class FakeSink:
    def __init__(self):
        self.alerts: list[Alert] = []

    def emit(self, alert):
        self.alerts.append(alert)


def make(persons):
    detector, sink = FakeDetector(persons), FakeSink()
    return WindowMonitor(detector, sink, ZONE, window_id="w1"), detector, sink


def feed(monitor, start, count, step=0.1):
    return [monitor.process(object(), start + i * step) for i in range(count)]


OUT = [PersonPose(left_hand=HAND_OUT)]
INSIDE = [PersonPose(left_hand=HAND_IN_BUS)]


def test_four_suspicious_frames_do_not_alert():
    monitor, _, sink = make(OUT)
    feed(monitor, 0.0, 4)
    assert sink.alerts == []


def test_fifth_suspicious_frame_alerts_once():
    monitor, _, sink = make(OUT)
    results = feed(monitor, 0.0, 5)
    assert results[:4] == [None] * 4
    assert results[4] is not None
    assert len(sink.alerts) == 1


def test_alert_describes_the_window():
    monitor, _, sink = make(OUT)
    feed(monitor, 0.0, 5)
    alert = sink.alerts[0]
    assert alert.source is AlertSource.WINDOW
    assert alert.key == "w1"
    assert alert.timestamp == 0.4


def test_staying_suspicious_does_not_repeat_within_cooldown():
    monitor, _, sink = make(OUT)
    feed(monitor, 0.0, 100)          # 10 seconds of continuous suspicion
    assert len(sink.alerts) == 1


def test_alerts_again_after_the_cooldown():
    monitor, _, sink = make(OUT)
    feed(monitor, 0.0, 5)            # first alert at 0.4 s
    feed(monitor, 25.0, 5)           # 25 s later: cooldown (20 s) is over
    assert len(sink.alerts) == 2


def test_person_inside_the_bus_never_alerts():
    monitor, _, sink = make(INSIDE)
    feed(monitor, 0.0, 50)
    assert sink.alerts == []


def test_empty_picture_never_alerts():
    monitor, _, sink = make([])
    feed(monitor, 0.0, 50)
    assert sink.alerts == []


def test_unsure_point_never_alerts():
    unsure = [PersonPose(left_hand=Point(300, 200, 0.05))]
    monitor, _, sink = make(unsure)
    feed(monitor, 0.0, 50)
    assert sink.alerts == []


def test_one_person_out_among_others_is_enough():
    monitor, _, sink = make(INSIDE + OUT)
    feed(monitor, 0.0, 5)
    assert len(sink.alerts) == 1


def test_detector_receives_the_image_and_the_time():
    monitor, detector, _ = make(OUT)
    image = object()
    monitor.process(image, 1.5)
    assert detector.calls == [(image, 1.5)]
