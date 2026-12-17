import pytest

from bus_safety.domain.models import PersonPose, Point
from bus_safety.domain.window_rule import WindowZone, person_is_suspicious, point_is_out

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


INSIDE = Point(300, 200, 0.9)    # in the window opening = out of the bus
FAR = Point(300, 600, 0.9)       # well inside the bus
UNSURE = Point(300, 200, 0.1)    # in the opening but the model is guessing


def test_person_with_head_out_is_suspicious():
    assert person_is_suspicious(PersonPose(head=INSIDE, left_hand=FAR, right_hand=FAR), ZONE) is True


def test_person_with_one_hand_out_is_suspicious():
    assert person_is_suspicious(PersonPose(head=FAR, left_hand=FAR, right_hand=INSIDE), ZONE) is True


def test_head_out_and_one_hand_in_is_still_suspicious():
    # the case discussed: head out, left hand in, right hand out
    assert person_is_suspicious(PersonPose(head=INSIDE, left_hand=FAR, right_hand=INSIDE), ZONE) is True


def test_person_with_everything_inside_the_bus_is_not_suspicious():
    assert person_is_suspicious(PersonPose(head=FAR, left_hand=FAR, right_hand=FAR), ZONE) is False


def test_person_whose_only_out_part_is_unsure_is_not_suspicious():
    assert person_is_suspicious(PersonPose(head=FAR, left_hand=UNSURE, right_hand=FAR), ZONE) is False


def test_person_with_no_points_is_not_suspicious():
    assert person_is_suspicious(PersonPose(), ZONE) is False
