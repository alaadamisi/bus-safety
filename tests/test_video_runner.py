"""The runner with the same FAKES as the system tests. No video, no model."""
from bus_safety.application.video_runner import RunResult, run_frames
from bus_safety.domain.models import AlertSource
from test_bus_system import build


def frames(n, step=0.1, start=0.0):
    return [(object(), start + i * step) for i in range(n)]


def test_empty_video_gives_zero_frames_and_no_alerts():
    system, *_ = build()
    assert run_frames(system, []) == RunResult(frames=0, alerts=())


def test_counts_every_frame():
    system, *_ = build()
    assert run_frames(system, frames(25)).frames == 25


def test_quiet_video_has_no_alerts():
    system, *_ = build()
    assert run_frames(system, frames(50)).alerts == ()


def test_hand_out_for_a_while_gives_one_window_alert():
    system, det, *_ = build()
    det.out = True
    result = run_frames(system, frames(60))     # 6 seconds
    assert [a.source for a in result.alerts] == [AlertSource.WINDOW]


def test_alerts_come_in_time_order():
    system, det, *_ = build()
    det.out = True
    result = run_frames(system, frames(300))    # 30 s: past the 20 s cooldown
    times = [a.timestamp for a in result.alerts]
    assert times == sorted(times)
    assert len(times) >= 2


def test_works_with_a_generator_not_only_a_list():
    system, *_ = build()
    gen = ((object(), i * 0.1) for i in range(7))
    assert run_frames(system, gen).frames == 7
