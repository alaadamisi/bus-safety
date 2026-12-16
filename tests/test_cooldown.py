import pytest
from bus_safety.domain.cooldown import AlertCooldown


def test_first_alert_is_allowed():
    assert AlertCooldown().try_alert("w1", now=0.0) is True


def test_second_alert_inside_20s_is_blocked():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=0.0)
    assert c.try_alert("w1", now=5.0) is False


def test_boundary_19_9_blocked_and_20_0_allowed():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=0.0)
    assert c.try_alert("w1", now=19.9) is False
    assert c.try_alert("w1", now=20.0) is True


def test_blocked_attempts_do_not_extend_the_cooldown():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=0.0)
    c.try_alert("w1", now=10.0)  # blocked
    c.try_alert("w1", now=19.0)  # blocked
    assert c.try_alert("w1", now=20.0) is True  # counted from 0, not from 19


def test_windows_are_independent():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=0.0)
    assert c.try_alert("w2", now=1.0) is True


def test_clock_going_backwards_allows_alert():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=100.0)
    assert c.try_alert("w1", now=50.0) is True


def test_reset_clears_everything():
    c = AlertCooldown(seconds=20)
    c.try_alert("w1", now=0.0)
    c.reset()
    assert c.try_alert("w1", now=1.0) is True


@pytest.mark.parametrize("bad", [0, -5])
def test_invalid_seconds_rejected(bad):
    with pytest.raises(ValueError):
        AlertCooldown(seconds=bad)
