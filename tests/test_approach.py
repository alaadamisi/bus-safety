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


# ---- smoothing over a time window -------------------------------------------

import pytest


def jittery(estimator, frames=24, step=0.125, speed=40.0):
    """A vehicle coming closer at `speed` px/s, its box jittering +-1 px. Returns the speeds."""
    out = []
    for k in range(frames):
        t = k * step
        noise = 1.0 if k % 2 else -1.0
        out.append(estimator.update(1, t, 100.0 - speed * t + noise))
    return [v for v in out if v is not None]


def test_smoothing_calms_the_jitter():
    raw = jittery(ApproachEstimator(window=0.0))
    smooth = jittery(ApproachEstimator(window=0.5))
    assert max(abs(v - 40.0) for v in raw) > 10          # raw jumps (about 16 px/s off)
    assert max(abs(v - 40.0) for v in smooth) < 5        # smoothed stays near the real 40


def test_no_speed_until_the_window_is_filled():
    e = ApproachEstimator(window=0.5)
    assert e.update(1, 0.0, 100.0) is None
    assert e.update(1, 0.25, 95.0) is None               # only 0.25 s of history
    assert e.update(1, 0.5, 90.0) == 20.0                # 10 px in 0.5 s


def test_window_zero_is_the_old_raw_behaviour():
    e = ApproachEstimator(window=0.0)
    e.update(1, 0.0, 100.0)
    assert e.update(1, 0.125, 99.0) == 8.0               # one frame is enough


def test_slow_frames_use_the_previous_frame():
    e = ApproachEstimator(window=0.5)
    e.update(1, 0.0, 100.0)
    assert e.update(1, 1.0, 90.0) == 10.0                # 1 s apart: more than the window


def test_old_sightings_do_not_dilute_a_new_movement():
    e = ApproachEstimator(window=0.5)
    for k in range(21):                                  # standing still for 10 s
        e.update(1, k * 0.5, 100.0)
    speed = e.update(1, 10.25, 90.0)
    # baseline = the newest sighting at least 0.5 s old: t=9.5, so 10 px in 0.75 s.
    # (Averaging over all 10 s of standing would give about 1 px/s.)
    assert speed == pytest.approx(10.0 / 0.75)


def test_history_does_not_grow():
    e = ApproachEstimator(window=0.5)
    for k in range(1000):
        e.update(1, k * 0.125, 100.0)
    assert len(e._history[1]) <= 6


def test_negative_window_is_rejected():
    with pytest.raises(ValueError):
        ApproachEstimator(window=-1.0)


def test_forget_clears_the_history():
    e = ApproachEstimator(window=0.5)
    e.update(1, 0.0, 100.0)
    e.forget(1)
    assert e.update(1, 1.0, 90.0) is None                # first sighting again
