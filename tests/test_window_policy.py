from bus_safety.domain.window_policy import WindowAlertPolicy


def run(p, window, pattern, start=0.0, step=0.2):
    """Feed a pattern like 'TTTTT'; return list of alert booleans."""
    return [p.update(window, c == "T", start + i * step) for i, c in enumerate(pattern)]


def test_no_alert_before_5_hits():
    assert not any(run(WindowAlertPolicy(), "w1", "TTTT"))


def test_alert_on_5th_hit():
    assert run(WindowAlertPolicy(), "w1", "TTTTT") == [False] * 4 + [True]


def test_continuous_hand_alerts_only_once_within_cooldown():
    # 30 frames x 0.2 s = 6 s, far less than 20 s
    assert sum(run(WindowAlertPolicy(), "w1", "T" * 30)) == 1


def test_alerts_again_after_cooldown_if_hand_still_out():
    p = WindowAlertPolicy()
    assert sum(run(p, "w1", "T" * 5, start=0.0)) == 1
    assert p.update("w1", True, 10.0) is False
    assert p.update("w1", True, 20.7) is False  # first alert at t=0.8, so 20.7 is 19.9 s later
    assert p.update("w1", True, 20.8) is True   # exactly 20 s later


def test_windows_do_not_mix_hits():
    p = WindowAlertPolicy()
    out = []
    for i in range(4):  # 4 hits on each window: neither reaches 5
        out.append(p.update("w1", True, i * 0.2))
        out.append(p.update("w2", True, i * 0.2))
    assert not any(out)


def test_cooldown_of_one_window_does_not_silence_another():
    p = WindowAlertPolicy()
    run(p, "w1", "TTTTT", start=0.0)
    assert run(p, "w2", "TTTTT", start=1.0)[-1] is True
