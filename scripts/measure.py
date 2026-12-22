r"""Measurement for the WINDOW videos (task W8): count hits, misses and false alerts.

Run from the project root:
    .venv\Scripts\python.exe scripts\measure.py
    .venv\Scripts\python.exe scripts\measure.py --events events\window_events.csv --trace-dir test_media

What it needs:
  * an event sheet (events\window_events.csv): what really happened, written by
    a person who watched the videos.
  * one trace file per video (test_media\trace_<video>.csv), written by
    run_bus.py --trace. The model is NOT run again here: the alerts are found
    by replaying the policy (5 of 8 frames, 20 s cooldown) over the trace.

Two views are printed:
  A  as the product is: one 20 s cooldown for the whole video.
  B  each separate stretch on its own: the policy starts again after 2 s
     without anyone suspicious. NOT the product. It shows what the 20 s
     cooldown hides in a short video.
The counting rules are at the top of src\bus_safety\application\measurement.py.

Measurement script, not product code.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bus_safety.application.measurement import (
    parse_events, parse_trace, replay_alerts, report_lines, score,
)

NOT_TESTED = """\
What this does NOT tell you (write it in the report):
  * It is a count on a few short videos of the same person(s), filmed by hand
    from OUTSIDE the car, on one or two cars. Not a measurement of the system.
  * The window zones were tuned by eye on these same videos.
  * 5 of 8 frames, the 20 s cooldown and the 0.5 confidence are provisional.
  * Event times come from a person watching; they are good to about half a second.
  * Speed of the model is not measured here (see the run_bus.py output, with the device name)."""


def read_csv(path):
    """Rows of a CSV file; lines starting with # are comments."""
    with open(path, newline="", encoding="utf-8") as f:
        lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]
    return list(csv.DictReader(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", default=str(ROOT / "events" / "window_events.csv"))
    parser.add_argument("--trace-dir", default=str(ROOT / "test_media"))
    parser.add_argument("--slack", type=float, default=1.0,
                        help="seconds of slack around each event (default 1)")
    parser.add_argument("--cooldown", type=float, default=20.0)
    args = parser.parse_args()

    events = parse_events(read_csv(args.events))
    videos = sorted({e.video for e in events})
    traces, own_alerts = {}, {}
    for video in videos:
        path = Path(args.trace_dir) / f"trace_{video}.csv"
        if not path.exists():
            sys.exit(f"missing trace file: {path}  (run run_bus.py --trace for video {video})")
        rows = read_csv(path)
        traces[video] = parse_trace(rows)
        own_alerts[video] = sum(int(r["alert"]) for r in rows)

    views = [
        ("VIEW A: as the product (one cooldown for the whole video)", None),
        ("VIEW B: each stretch on its own (policy restarts after 2 s quiet; NOT the product)", 2.0),
    ]
    for title, rearm in views:
        scores = [score(v, events, replay_alerts(traces[v], args.cooldown, rearm_after=rearm),
                        args.slack) for v in videos]
        print("\n".join(report_lines(scores, f"{title}, cooldown {args.cooldown:g} s, "
                                               f"slack {args.slack:g} s")))
        print()

    print("Check: the replay of view A must give the same number of alerts as the real run.")
    for v in videos:
        replayed = len(replay_alerts(traces[v], args.cooldown))
        verdict = "OK" if replayed == own_alerts[v] else "DIFFERENT (the trace came from other settings?)"
        print(f"  video {v}: replay {replayed}, the run itself {own_alerts[v]}  {verdict}")
    print()
    print(NOT_TESTED)


if __name__ == "__main__":
    main()
