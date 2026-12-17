import pytest

from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.models import BoundingBox

ZONE = DangerZone(x1=0, y1=0, x2=100, y2=100)


def test_box_centre_inside_is_in_zone():
    assert ZONE.contains(BoundingBox(40, 40, 60, 60)) is True


def test_box_centre_outside_is_not_in_zone():
    assert ZONE.contains(BoundingBox(200, 200, 220, 220)) is False


def test_only_the_centre_counts_not_the_edges():
    # the box overlaps the zone, but its centre (110, 50) is outside
    assert ZONE.contains(BoundingBox(90, 40, 130, 60)) is False


def test_centre_exactly_on_the_border_counts_as_inside():
    assert ZONE.contains(BoundingBox(90, 40, 110, 60)) is True   # centre (100, 50)


def test_bad_zone_is_rejected():
    with pytest.raises(ValueError):
        DangerZone(x1=100, y1=0, x2=0, y2=100)
