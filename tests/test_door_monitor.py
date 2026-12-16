import pytest
from bus_safety.domain.door_monitor import DoorMonitorSchedule, DoorState

OPEN, CLOSED, UNKNOWN = DoorState.OPEN, DoorState.CLOSED, DoorState.UNKNOWN


def test_open_door_is_monitored():
    assert DoorMonitorSchedule().is_active(OPEN, now=0.0) is True


def test_unknown_state_is_monitored_for_safety():
    assert DoorMonitorSchedule().is_active(UNKNOWN, now=0.0) is True


def test_door_closed_from_the_start_is_not_monitored():
    assert DoorMonitorSchedule().is_active(CLOSED, now=0.0) is False


def test_still_monitored_during_grace_after_closing():
    s = DoorMonitorSchedule(grace_seconds=5)
    s.is_active(OPEN, now=10.0)
    assert s.is_active(CLOSED, now=12.0) is True


def test_grace_boundary_5_0_active_and_5_1_not():
    s = DoorMonitorSchedule(grace_seconds=5)
    s.is_active(OPEN, now=10.0)
    assert s.is_active(CLOSED, now=15.0) is True
    assert s.is_active(CLOSED, now=15.1) is False


def test_stays_off_after_grace_until_reopened():
    s = DoorMonitorSchedule(grace_seconds=5)
    s.is_active(OPEN, now=0.0)
    assert s.is_active(CLOSED, now=100.0) is False
    assert s.is_active(OPEN, now=101.0) is True


def test_unknown_after_close_restarts_monitoring():
    s = DoorMonitorSchedule(grace_seconds=5)
    s.is_active(OPEN, now=0.0)
    s.is_active(CLOSED, now=30.0)
    assert s.is_active(UNKNOWN, now=31.0) is True
    assert s.is_active(CLOSED, now=33.0) is True  # grace counted from the unknown moment


def test_clock_going_backwards_stays_active():
    s = DoorMonitorSchedule(grace_seconds=5)
    s.is_active(OPEN, now=100.0)
    assert s.is_active(CLOSED, now=50.0) is True


def test_negative_grace_rejected():
    with pytest.raises(ValueError):
        DoorMonitorSchedule(grace_seconds=-1)
