"""Measurement (W8): compare the alerts of the system with what REALLY happened.

Two inputs, both plain data (this file reads no file and runs no model):
  * an event sheet: for each video, stretches of time and whether the driver
    SHOULD be alerted during them. Written by a person who watched the video.
  * a trace: one row per frame, "was someone suspicious in the zone?"
    (scripts/run_bus.py --trace writes it).

The alerts are found by replaying the window alert policy (5 of the last 8
frames, then the 20 s cooldown) over the trace. That is exactly what the live
system does with the same frames, so the model does not have to run again.
A second view re-arms the policy after 2 s without anyone suspicious, to see
what the cooldown hides (that view is not the product).

Counting rules (every number in the report comes from these):
  * an alert is a HIT for a "should alert" event if its time is inside
    [start - slack, end + slack]. `slack` (default 1 s) covers that the
    times of a person watching are only good to about half a second.
  * a "should alert" event with no alert in that range is MISSED.
  * an alert that is not inside any "should alert" event is a FALSE ALERT,
    also when it falls inside a "no alert" event.
  * delay = time of the first hit minus the start of the event (can be
    negative: the person's start time was a little late).

This is a count on a few short videos of the same person(s), with zones and
numbers tuned on the same videos. It is a check that the pieces work, not a
measurement of how good the system is on other cars, people and days.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from bus_safety.domain.window_policy import WindowAlertPolicy

YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0"}


@dataclass(frozen=True)
class Event:
    video: str
    start: float
    end: float
    expect_alert: bool
    note: str = ""

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"event {self.video} {self.start}-{self.end}: end is before start")


def parse_events(rows: Iterable[Mapping[str, str]]) -> list[Event]:
    """Rows with the columns video, start, end, expect_alert (yes/no), note."""
    events = []
    for row in rows:
        answer = row["expect_alert"].strip().lower()
        if answer not in YES | NO:
            raise ValueError(f"expect_alert must be yes or no, got {row['expect_alert']!r}")
        events.append(Event(
            video=row["video"].strip(),
            start=float(row["start"]),
            end=float(row["end"]),
            expect_alert=answer in YES,
            note=(row.get("note") or "").strip(),
        ))
    return events


def parse_trace(rows: Iterable[Mapping[str, str]]) -> list[tuple[float, bool]]:
    """Rows with the columns t and suspicious (0/1). Other columns are ignored."""
    return [(float(row["t"]), row["suspicious"].strip() in ("1", "True", "true"))
            for row in rows]


def replay_alerts(trace: list[tuple[float, bool]], cooldown_seconds: float,
                  window_id: str = "w1", rearm_after: float | None = None) -> list[float]:
    """Times at which the window policy would alert on this trace.

    rearm_after None: exactly the product (one policy for the whole video, so
    the cooldown can hide a later event).
    rearm_after N: the policy starts again after N seconds without anyone
    suspicious. That is NOT the product. It shows what the rule alone does for
    each separate stretch, without the cooldown hiding the later ones.
    """
    policy = WindowAlertPolicy(cooldown_seconds=cooldown_seconds)
    alerts, last_suspicious = [], None
    for t, suspicious in trace:
        if suspicious:
            last_suspicious = t
        elif (rearm_after is not None and last_suspicious is not None
              and t - last_suspicious >= rearm_after):
            policy = WindowAlertPolicy(cooldown_seconds=cooldown_seconds)
            last_suspicious = None
        if policy.update(window_id, suspicious, t):
            alerts.append(t)
    return alerts


@dataclass(frozen=True)
class EventResult:
    event: Event
    alert_times: tuple[float, ...]          # alerts inside the (widened) event

    @property
    def hit(self) -> bool:
        return bool(self.alert_times)

    @property
    def delay(self) -> float | None:
        return self.alert_times[0] - self.event.start if self.alert_times else None


@dataclass(frozen=True)
class Score:
    video: str
    results: tuple[EventResult, ...]
    false_alerts: tuple[float, ...]

    @property
    def should_alert(self) -> int:
        return sum(1 for r in self.results if r.event.expect_alert)

    @property
    def hits(self) -> int:
        return sum(1 for r in self.results if r.event.expect_alert and r.hit)

    @property
    def missed(self) -> int:
        return self.should_alert - self.hits


def score(video: str, events: Iterable[Event], alerts: Iterable[float],
          slack: float = 1.0) -> Score:
    """Compare the alerts of ONE video with the events of that video."""
    mine = [e for e in events if e.video == video]
    alerts = sorted(alerts)
    wanted = [e for e in mine if e.expect_alert]

    def wanted_here(a: float) -> bool:
        return any(e.start - slack <= a <= e.end + slack for e in wanted)

    results = []
    for e in mine:
        if e.expect_alert:
            inside = tuple(a for a in alerts if e.start - slack <= a <= e.end + slack)
        else:   # a "no alert" event: only the alerts that no wanted event explains
            inside = tuple(a for a in alerts if e.start <= a <= e.end and not wanted_here(a))
        results.append(EventResult(e, inside))
    false_alerts = tuple(a for a in alerts if not wanted_here(a))
    return Score(video, tuple(results), false_alerts)


def report_lines(scores: list[Score], title: str) -> list[str]:
    """A readable report of several videos, with totals."""
    lines = [title]
    for s in scores:
        lines.append(f"  video {s.video}")
        for r in s.results:
            e = r.event
            wish = "alert" if e.expect_alert else "no alert"
            if e.expect_alert:
                got = (f"HIT, first alert {r.alert_times[0]:.2f} s (delay {r.delay:+.2f} s)"
                       if r.hit else "MISSED")
            else:
                got = "alerts inside: " + ", ".join(f"{a:.2f} s" for a in r.alert_times) \
                    if r.alert_times else "quiet"
            lines.append(f"    {e.start:5.1f}-{e.end:5.1f} s  should: {wish:<9}  {got}   [{e.note}]")
        for a in s.false_alerts:
            lines.append(f"    FALSE ALERT at {a:.2f} s (not inside any 'should alert' event)")
    total_should = sum(s.should_alert for s in scores)
    total_hits = sum(s.hits for s in scores)
    total_false = sum(len(s.false_alerts) for s in scores)
    lines.append(f"  TOTAL: should alert {total_should}, hit {total_hits}, "
                 f"missed {total_should - total_hits}, false alerts {total_false}")
    return lines
