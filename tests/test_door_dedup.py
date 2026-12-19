from bus_safety.domain.door_dedup import OncePerVehicleLevel
from bus_safety.domain.models import AlertLevel

W, C = AlertLevel.WARNING, AlertLevel.CRITICAL


def test_first_warning_alerts():
    assert OncePerVehicleLevel().try_alert(1, W) is True


def test_same_vehicle_same_level_does_not_repeat():
    d = OncePerVehicleLevel()
    d.try_alert(1, W)
    assert d.try_alert(1, W) is False
    assert d.try_alert(1, W) is False


def test_escalation_to_critical_alerts_again():
    d = OncePerVehicleLevel()
    d.try_alert(1, W)
    assert d.try_alert(1, C) is True


def test_critical_does_not_repeat_either():
    d = OncePerVehicleLevel()
    d.try_alert(1, C)
    assert d.try_alert(1, C) is False


def test_another_vehicle_has_its_own_memory():
    d = OncePerVehicleLevel()
    d.try_alert(1, W)
    assert d.try_alert(2, W) is True


def test_no_level_never_alerts():
    assert OncePerVehicleLevel().try_alert(1, None) is False


def test_forgotten_vehicle_can_alert_again():
    d = OncePerVehicleLevel()
    d.try_alert(1, W)
    d.forget(1)
    assert d.try_alert(1, W) is True


def test_forget_does_not_touch_other_vehicles():
    d = OncePerVehicleLevel()
    d.try_alert(1, W)
    d.try_alert(2, W)
    d.forget(1)
    assert d.try_alert(2, W) is False


def test_forget_unknown_vehicle_is_harmless():
    OncePerVehicleLevel().forget(99)


def test_warning_after_critical_does_not_alert():
    d = OncePerVehicleLevel()
    d.try_alert(1, C)
    assert d.try_alert(1, W) is False


def test_warning_after_critical_only_for_the_same_vehicle():
    d = OncePerVehicleLevel()
    d.try_alert(1, C)
    assert d.try_alert(2, W) is True


def test_forgotten_vehicle_can_warn_again_after_critical():
    d = OncePerVehicleLevel()
    d.try_alert(1, C)
    d.forget(1)
    assert d.try_alert(1, W) is True
