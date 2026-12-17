import pytest

from bus_safety.domain.approach import time_to_collision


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
