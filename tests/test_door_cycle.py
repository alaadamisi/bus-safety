"""The whole door cycle with FAKE tracker, FAKE door button and FAKE screen."""
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import (
    AlertLevel, AlertSource, BoundingBox, VehicleDetection, VehicleFrame,
)

DOOR_POINT = (0.0, 0.0)
ZONE = DangerZone(x1=-1000, y1=-1000, x2=1000, y2=1000)   # big: everything is inside
SMALL_ZONE = DangerZone(x1=-50, y1=-50, x2=50, y2=50)


def vehicle(track_id, distance):
    """A vehicle whose box centre is `distance` pixels from the door point, on the x axis."""
    return VehicleDetection(track_id, BoundingBox(distance - 5, -5, distance + 5, 5), 0.9)


class FakeTracker:
    """Returns what the test puts in `vehicles` at each call; counts the calls."""
    def __init__(self):
        self.vehicles = []
        self.calls = 0

    def track(self, image, timestamp):
        self.calls += 1
        return VehicleFrame(timestamp=timestamp, vehicles=tuple(self.vehicles))


class FakeDoor:
    def __init__(self, state=DoorState.OPEN):
        self._state = state

    def set(self, state):
        self._state = state

    def state(self):
        return self._state


class FakeSink:
    def __init__(self):
        self.alerts = []

    def emit(self, alert):
        self.alerts.append(alert)


def make(zone=ZONE, state=DoorState.OPEN, **options):
    tracker, door, sink = FakeTracker(), FakeDoor(state), FakeSink()
    return DoorMonitor(tracker, door, sink, zone, DOOR_POINT, **options), tracker, door, sink


def see(monitor, tracker, time, *vehicles):
    tracker.vehicles = list(vehicles)
    return monitor.process(object(), time)


def test_first_sighting_never_alerts():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    assert sink.alerts == []


def test_approaching_slowly_gives_a_warning():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 90))      # 10 px/s, ttc 9 s
    assert [a.level for a in sink.alerts] == [AlertLevel.WARNING]


def test_warning_then_critical_then_silence():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 90))      # warning
    see(monitor, tracker, 2.0, vehicle(1, 60))      # 30 px/s, ttc 2 s -> critical
    see(monitor, tracker, 3.0, vehicle(1, 30))      # still critical: no new alert
    see(monitor, tracker, 3.5, vehicle(1, 15))
    assert [a.level for a in sink.alerts] == [AlertLevel.WARNING, AlertLevel.CRITICAL]


def test_alert_describes_the_vehicle():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(7, 100))
    see(monitor, tracker, 1.0, vehicle(7, 90))
    alert = sink.alerts[0]
    assert alert.source is AlertSource.DOOR
    assert alert.key == "vehicle-7"
    assert alert.timestamp == 1.0


def test_standing_vehicle_never_alerts():
    monitor, tracker, _, sink = make()
    for t in range(10):
        see(monitor, tracker, float(t), vehicle(1, 100))
    assert sink.alerts == []


def test_vehicle_moving_away_never_alerts():
    monitor, tracker, _, sink = make()
    for t, d in enumerate([100, 120, 140, 160]):
        see(monitor, tracker, float(t), vehicle(1, d))
    assert sink.alerts == []


def test_approaching_outside_the_zone_never_alerts():
    monitor, tracker, _, sink = make(zone=SMALL_ZONE)
    see(monitor, tracker, 0.0, vehicle(1, 300))
    see(monitor, tracker, 1.0, vehicle(1, 200))     # fast, but far outside the zone
    assert sink.alerts == []


def test_two_vehicles_are_judged_separately():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100), vehicle(2, 100))
    see(monitor, tracker, 1.0, vehicle(1, 90), vehicle(2, 100))   # only vehicle 1 comes closer
    assert [a.key for a in sink.alerts] == ["vehicle-1"]


def test_closed_door_that_was_never_open_does_nothing_and_skips_the_tracker():
    monitor, tracker, _, sink = make(state=DoorState.CLOSED)
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 50))
    assert sink.alerts == []
    assert tracker.calls == 0


def test_unknown_door_state_is_still_watched():
    monitor, tracker, _, _ = make(state=DoorState.UNKNOWN)
    see(monitor, tracker, 0.0, vehicle(1, 100))
    assert tracker.calls == 1


def test_door_just_closed_is_watched_for_five_seconds_then_not():
    monitor, tracker, door, _ = make(state=DoorState.OPEN)
    see(monitor, tracker, 10.0, vehicle(1, 100))    # open: watched
    door.set(DoorState.CLOSED)
    see(monitor, tracker, 14.0, vehicle(1, 100))    # 4 s after: still watched
    assert tracker.calls == 2
    see(monitor, tracker, 15.1, vehicle(1, 100))    # more than 5 s after: not watched
    assert tracker.calls == 2


# ---- forgetting vehicles that are gone ------------------------------------

import pytest

from bus_safety.domain.approach import ApproachEstimator


def jitter_only(monitor, tracker, frames=20):
    """A vehicle that does NOT move, its box jittering 5 px, 8 frames per second."""
    for k in range(frames):
        see(monitor, tracker, k * 0.125, vehicle(1, 100 + (5 if k % 2 else -5)))


def test_a_standing_vehicle_with_a_jittery_box_does_not_alert():
    monitor, tracker, _, sink = make()                 # smoothing on (default)
    jitter_only(monitor, tracker)
    assert sink.alerts == []


def test_without_smoothing_the_same_jitter_gives_a_false_alert():
    # this is WHY smoothing exists: raw 10 px in 0.125 s looks like 80 px/s, ttc 1.2 s
    monitor, tracker, _, sink = make(estimator=ApproachEstimator(window=0.0))
    jitter_only(monitor, tracker)
    assert [a.level for a in sink.alerts] == [AlertLevel.CRITICAL]


def test_vehicle_gone_for_a_long_time_is_forgotten_and_can_alert_again():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 50))       # 50 px/s, 1 s: critical
    see(monitor, tracker, 2.0)                        # the vehicle leaves
    see(monitor, tracker, 20.0, vehicle(1, 100))     # same id, 18 s later: a NEW vehicle
    see(monitor, tracker, 21.0, vehicle(1, 50))      # critical again
    assert [a.level for a in sink.alerts] == [AlertLevel.CRITICAL, AlertLevel.CRITICAL]


def test_vehicle_lost_for_a_moment_keeps_its_memory():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 50))       # critical, announced
    see(monitor, tracker, 2.0)                        # lost for 3 s only (less than 5)
    see(monitor, tracker, 4.0, vehicle(1, 20))       # back: still critical, no repeat
    assert [a.level for a in sink.alerts] == [AlertLevel.CRITICAL]


def test_old_speed_is_not_used_for_a_returning_vehicle():
    monitor, tracker, _, sink = make()
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 30.0, vehicle(1, 90))      # forgotten in between: first sighting again
    assert sink.alerts == []                          # (old memory would give a 0.33 px/s warning)


def test_memory_does_not_grow_with_new_vehicles():
    monitor, tracker, _, _ = make()
    for i in range(100):
        see(monitor, tracker, i * 10.0, vehicle(i, 100))   # a new vehicle every 10 s
    assert len(monitor._last_seen) == 1


def test_forget_after_can_be_changed():
    monitor, tracker, _, sink = make(forget_after=1.0)
    see(monitor, tracker, 0.0, vehicle(1, 100))
    see(monitor, tracker, 1.0, vehicle(1, 50))       # critical
    see(monitor, tracker, 2.0)
    see(monitor, tracker, 4.0, vehicle(1, 100))      # 3 s > 1 s: forgotten
    see(monitor, tracker, 5.0, vehicle(1, 50))
    assert len(sink.alerts) == 2


def test_forget_after_must_be_positive():
    with pytest.raises(ValueError):
        make(forget_after=0)
