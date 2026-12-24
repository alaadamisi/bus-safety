import pytest

from bus_safety.domain.door_level import alert_level
from bus_safety.domain.models import AlertLevel


def test_outside_danger_zone_no_alert_even_if_very_close_in_time():
    assert alert_level(in_danger_zone=False, ttc=1.0) is None


def test_inside_zone_but_not_approaching_no_alert():
    assert alert_level(in_danger_zone=True, ttc=None) is None


def test_just_under_ten_seconds_is_warning():
    assert alert_level(in_danger_zone=True, ttc=9.9) is AlertLevel.WARNING


def test_exactly_ten_seconds_gives_no_alert():
    # "less than 10": the limit itself is NOT a warning
    assert alert_level(in_danger_zone=True, ttc=10.0) is None


def test_almost_still_vehicle_gives_no_alert():
    # the closest of the four old warnings in door video 1942
    assert alert_level(in_danger_zone=True, ttc=33.9) is None


def test_just_under_three_seconds_is_critical():
    assert alert_level(in_danger_zone=True, ttc=2.9) is AlertLevel.CRITICAL


def test_exactly_three_seconds_is_still_warning():
    # brief says "less than 3": the limit itself is NOT critical
    assert alert_level(in_danger_zone=True, ttc=3.0) is AlertLevel.WARNING


def test_just_over_three_seconds_is_warning():
    assert alert_level(in_danger_zone=True, ttc=3.1) is AlertLevel.WARNING


def test_vehicle_already_at_the_door_is_critical():
    assert alert_level(in_danger_zone=True, ttc=0.0) is AlertLevel.CRITICAL


def test_negative_ttc_is_rejected():
    with pytest.raises(ValueError):
        alert_level(in_danger_zone=True, ttc=-1.0)


def test_limit_can_be_changed():
    assert alert_level(True, 4.0, critical_ttc=5.0) is AlertLevel.CRITICAL


def test_warning_limit_can_be_changed():
    assert alert_level(True, 12.0, warning_ttc=15.0) is AlertLevel.WARNING


def test_warning_limit_below_the_critical_limit_is_rejected():
    with pytest.raises(ValueError):
        alert_level(True, 1.0, critical_ttc=3.0, warning_ttc=2.0)
