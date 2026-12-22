"""Measurement logic with small made-up traces. No model, no video."""
import pytest

from bus_safety.application.measurement import (
    Event, parse_events, parse_trace, replay_alerts, report_lines, score,
)


def trace(*stretches, end=20.0, step=0.1):
    """A trace at 10 frames/s; suspicious inside each (from, to) stretch."""
    out = []
    for k in range(int(round(end / step)) + 1):
        t = round(k * step, 3)                  # no float drift
        out.append((t, any(a <= t <= b for a, b in stretches)))
    return out


# ---- reading the sheets ----------------------------------------------------

def test_events_are_read_from_rows():
    rows = [{"video": "1", "start": "4.3", "end": "10.5", "expect_alert": "yes", "note": "hand"},
            {"video": "1", "start": "11", "end": "16", "expect_alert": "No", "note": ""}]
    events = parse_events(rows)
    assert events[0] == Event("1", 4.3, 10.5, True, "hand")
    assert events[1].expect_alert is False


def test_bad_yes_no_is_rejected():
    with pytest.raises(ValueError):
        parse_events([{"video": "1", "start": "0", "end": "1", "expect_alert": "maybe"}])


def test_event_end_before_start_is_rejected():
    with pytest.raises(ValueError):
        Event("1", 5.0, 4.0, True)


def test_trace_rows_are_read():
    rows = [{"t": "0.000", "people": "0", "suspicious": "0", "alert": "0"},
            {"t": "0.033", "people": "1", "suspicious": "1", "alert": "0"}]
    assert parse_trace(rows) == [(0.0, False), (0.033, True)]


# ---- replaying the policy --------------------------------------------------

def test_alert_comes_after_five_suspicious_frames():
    alerts = replay_alerts(trace((2.0, 5.0)), cooldown_seconds=20)
    assert alerts == [2.4]                       # 5th suspicious frame: 2.0, 2.1, 2.2, 2.3, 2.4


def test_short_blip_gives_no_alert():
    assert replay_alerts(trace((2.0, 2.2)), cooldown_seconds=20) == []


def test_cooldown_hides_the_second_event_and_rearming_shows_it():
    t = trace((2.0, 4.0), (8.0, 10.0))
    assert replay_alerts(t, cooldown_seconds=20) == [2.4]
    assert replay_alerts(t, cooldown_seconds=20, rearm_after=2.0) == [2.4, 8.4]


def test_rearming_does_not_repeat_inside_one_stretch():
    t = trace((2.0, 9.0))
    assert replay_alerts(t, cooldown_seconds=20, rearm_after=2.0) == [2.4]


def test_short_gap_inside_a_stretch_does_not_rearm():
    t = trace((2.0, 4.0), (4.5, 8.0))                  # gap of 0.5 s only
    assert replay_alerts(t, cooldown_seconds=20, rearm_after=2.0) == [2.4]


# ---- scoring ---------------------------------------------------------------

EVENTS = [Event("v", 2.0, 4.0, True, "hand out"),
          Event("v", 5.0, 7.0, False, "inside"),
          Event("v", 8.0, 10.0, True, "head out")]


def test_all_events_caught_no_false_alerts():
    s = score("v", EVENTS, [2.4, 8.4])
    assert (s.should_alert, s.hits, s.missed, s.false_alerts) == (2, 2, 0, ())
    assert s.results[0].delay == pytest.approx(0.4)


def test_missed_event_is_counted():
    s = score("v", EVENTS, [2.4])
    assert (s.hits, s.missed) == (1, 1)
    assert s.results[2].hit is False and s.results[2].delay is None


def test_alert_in_a_no_alert_event_is_false():
    s = score("v", EVENTS, [2.4, 6.0, 8.4])
    assert s.false_alerts == (6.0,)
    assert s.results[1].alert_times == (6.0,)


def test_alert_far_from_any_event_is_false():
    s = score("v", EVENTS, [15.0])
    assert s.false_alerts == (15.0,) and s.hits == 0


def test_slack_lets_a_slightly_early_alert_count():
    assert score("v", EVENTS, [1.5], slack=1.0).hits == 1
    assert score("v", EVENTS, [1.5], slack=0.2).hits == 0


def test_only_the_events_of_that_video_are_used():
    other = EVENTS + [Event("w", 0.0, 1.0, True)]
    assert score("v", other, [2.4, 8.4]).should_alert == 2


def test_no_events_means_every_alert_is_false():
    assert score("z", EVENTS, [1.0, 2.0]).false_alerts == (1.0, 2.0)


# ---- from trace to score, the real use -------------------------------------

def test_cooldown_makes_a_miss_that_rearming_does_not():
    t = trace((2.0, 4.0), (8.0, 10.0))
    with_cooldown = score("v", EVENTS, replay_alerts(t, 20))
    without = score("v", EVENTS, replay_alerts(t, 20, rearm_after=2.0))
    assert (with_cooldown.hits, with_cooldown.missed) == (1, 1)
    assert (without.hits, without.missed) == (2, 0)


def test_report_has_totals_and_marks_problems():
    s = score("v", EVENTS, [2.4, 6.0])
    text = "\n".join(report_lines([s], "view A"))
    assert text.startswith("view A")
    assert "MISSED" in text
    assert "alerts inside: 6.00 s" in text
    assert "FALSE ALERT at 6.00 s" in text
    assert "TOTAL: should alert 2, hit 1, missed 1, false alerts 1" in text


def test_alert_just_after_a_no_alert_event_belongs_to_the_next_wanted_event():
    # 7.7 s is inside the slack of the "head out" event (7.5-11): not a false alert,
    # and it is not listed under the "no alert" event 5-7 either
    s = score("v", [Event("v", 5.0, 7.0, False, "inside"),
                    Event("v", 7.5, 11.0, True, "head out")], [7.7])
    assert s.false_alerts == ()
    assert s.results[0].alert_times == ()
    assert s.hits == 1
