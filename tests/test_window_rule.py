import pytest

from bus_safety.domain.models import Point
from bus_safety.domain.window_rule import WindowZone, point_is_out

ZONE = WindowZone(x1=100, y1=100, x2=500, y2=300)


def test_reliable_point_inside_zone_is_out():
    assert point_is_out(Point(300, 200, 0.9), ZONE) is True


def test_reliable_point_outside_zone_is_not_out():
    assert point_is_out(Point(300, 400, 0.9), ZONE) is False


def test_unsure_point_inside_zone_is_ignored():
    # the answer to the understanding question: low confidence = no alert
    assert point_is_out(Point(300, 200, 0.05), ZONE) is False


def test_missing_point_is_not_out():
    assert point_is_out(None, ZONE) is False


def test_point_exactly_on_zone_border_counts_as_inside():
    assert point_is_out(Point(100, 100, 0.9), ZONE) is True


def test_confidence_exactly_at_minimum_is_reliable():
    assert point_is_out(Point(300, 200, 0.5), ZONE, min_confidence=0.5) is True


def test_just_below_minimum_is_unreliable():
    assert point_is_out(Point(300, 200, 0.49), ZONE, min_confidence=0.5) is False


def test_bad_zone_is_rejected():
    with pytest.raises(ValueError):
        WindowZone(x1=500, y1=100, x2=100, y2=300)
