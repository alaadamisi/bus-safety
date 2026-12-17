import pytest

from bus_safety.domain.approach import ApproachEstimator, distance_to_door, time_to_collision
from bus_safety.domain.models import BoundingBox


def test_ten_metres_at_five_per_second_is_two_seconds():
    assert time_to_collision(distance=10, closing_speed=5) == 2.0


def test_standing_vehicle_has_no_ttc():
    assert time_to_collision(distance=10, closing_speed=0) is None


def test_vehicle_moving_away_has_no_ttc():
    assert time_to_collision(distance=10, closing_speed=-3) is None


def test_vehicle_already_at_the_door_has_ttc_zero():
    assert time_to_collision(distance=0, closing_speed=4) == 0.0


def test_negative_distance_is_rejected():
    with pytest.raises(ValueError):
        time_to_collision(distance=-1, closing_speed=4)


def test_exactly_three_seconds():
    assert time_to_collision(distance=9, closing_speed=3) == 3.0


# ---- distance_to_door -------------------------------------------------

def test_distance_uses_the_centre_of_the_box():
    box = BoundingBox(0, 0, 6, 8)          # centre is (3, 4)
    assert distance_to_door(box, (0, 0)) == 5.0


def test_distance_is_zero_when_centre_is_on_the_door_point():
    box = BoundingBox(0, 0, 10, 10)        # centre is (5, 5)
    assert distance_to_door(box, (5, 5)) == 0.0


# ---- ApproachEstimator ------------------------------------------------

def test_first_sighting_has_no_speed():
    assert ApproachEstimator().update(1, 0.0, 100.0) is None


def test_coming_closer_gives_positive_speed():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    assert e.update(1, 1.0, 80.0) == 20.0


def test_moving_away_gives_negative_speed():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    assert e.update(1, 1.0, 130.0) == -30.0


def test_standing_still_gives_zero_speed():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    assert e.update(1, 0.5, 100.0) == 0.0


def test_speed_uses_the_time_between_frames():
    e = ApproachEstimator()
    e.update(1, 10.0, 100.0)
    assert e.update(1, 10.5, 90.0) == 20.0      # 10 px in half a second


def test_each_vehicle_has_its_own_history():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    assert e.update(2, 1.0, 50.0) is None       # vehicle 2 is new, not compared with vehicle 1


def test_time_that_does_not_move_forward_gives_no_speed():
    e = ApproachEstimator()
    e.update(1, 5.0, 100.0)
    assert e.update(1, 5.0, 90.0) is None
    assert e.update(1, 4.0, 90.0) is None


def test_forgotten_vehicle_starts_again():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    e.forget(1)
    assert e.update(1, 1.0, 50.0) is None


def test_forget_unknown_vehicle_is_harmless():
    ApproachEstimator().forget(99)


def test_speed_and_ttc_work_together():
    e = ApproachEstimator()
    e.update(1, 0.0, 100.0)
    speed = e.update(1, 1.0, 70.0)             # 30 px per second
    assert time_to_collision(70.0, speed) == pytest.approx(70.0 / 30.0)
