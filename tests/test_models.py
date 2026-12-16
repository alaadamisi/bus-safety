import dataclasses

import pytest

from bus_safety.domain.models import (
    Alert, AlertLevel, AlertSource, BoundingBox, PersonPose, Point,
    PoseFrame, VehicleDetection, VehicleFrame,
)


def test_point_accepts_confidence_at_both_ends():
    assert Point(1, 2, 0.0).confidence == 0.0
    assert Point(1, 2, 1.0).confidence == 1.0


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_point_rejects_confidence_outside_0_1(bad):
    with pytest.raises(ValueError):
        Point(1, 2, bad)


def test_models_are_immutable():
    p = Point(1, 2, 0.9)
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.x = 5


def test_person_pose_points_are_optional():
    person = PersonPose()
    assert person.head is None and person.left_hand is None and person.right_hand is None


def test_pose_frame_defaults_to_no_persons():
    assert PoseFrame(timestamp=0.0).persons == ()


def test_negative_timestamp_rejected():
    with pytest.raises(ValueError):
        PoseFrame(timestamp=-0.1)
    with pytest.raises(ValueError):
        VehicleFrame(timestamp=-1)


def test_box_geometry():
    b = BoundingBox(10, 20, 110, 70)
    assert (b.width, b.height, b.area) == (100, 50, 5000)
    assert b.center == (60, 45)


@pytest.mark.parametrize("coords", [(10, 10, 10, 20), (10, 10, 20, 10), (20, 10, 10, 20), (10, 20, 20, 10)])
def test_box_must_have_positive_size(coords):
    with pytest.raises(ValueError):
        BoundingBox(*coords)


def test_vehicle_confidence_validated():
    box = BoundingBox(0, 0, 10, 10)
    assert VehicleDetection(1, box, 0.5).kind == "vehicle"
    with pytest.raises(ValueError):
        VehicleDetection(1, box, 1.5)


def test_alert_needs_key_and_message():
    ok = Alert(AlertSource.WINDOW, AlertLevel.WARNING, "w1", "hand out", 1.0)
    assert ok.key == "w1"
    with pytest.raises(ValueError):
        Alert(AlertSource.WINDOW, AlertLevel.WARNING, "", "hand out", 1.0)
    with pytest.raises(ValueError):
        Alert(AlertSource.DOOR, AlertLevel.CRITICAL, "d1", "", 1.0)
