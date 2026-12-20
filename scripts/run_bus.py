r"""Run the WHOLE bus system (BusSafetySystem) with Samer's parts, on a video or a camera.

Run from the project root:
    .venv\Scripts\python.exe scripts\run_bus.py --source test_media\window.mp4 --config config\front.json
    .venv\Scripts\python.exe scripts\run_bus.py --source test_media\window.mp4 --config config\front.json --no-show

What is real here:   the video/camera (Samer), the zone file (Samer), the pose
                     model (shared pose_yolo.py), the window rules (ours), the
                     screen and sound alert (Samer).
What is NOT real:    the DOOR. It gets "no vehicles" and "door always closed",
                     so it never alerts. It is wired in so the whole system is
                     tested as one piece.

Limits:
  * one window only: BusSafetySystem takes one WindowMonitor. If the zone file
    has several windows, only the FIRST is used (a warning is printed).
  * time is VIDEO time (frame number / fps) for a video file.
  * --no-show runs without a window: use it for measurement.
  * --trace FILE.csv writes one row per frame (time, people, suspicious, alert)
    and the run prints the stretches of time when the rule saw someone
    "suspicious". This does NOT depend on the 20 s cooldown, so it shows what
    the cooldown hides after the first alert.
Experiment / measurement script, not product code.
"""
import argparse
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bus_safety.adapters.pose_yolo import CachedPoseDetector, YoloPoseDetector
from bus_safety.adapters.window_alert import WindowAlertSink
from bus_safety.adapters.window_camera import OpenCVFrameSource
from bus_safety.adapters.window_config import WindowConfig
from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.window_rule import DEFAULT_MIN_CONFIDENCE, person_is_suspicious
from run_video import DoorAlwaysClosed, NoVehicles


def build_system(detector, sink, config):
    """The whole system: the first window of the config + a door that never alerts."""
    window_id, zone = next(iter(config.zones.items()))
    if len(config.zones) > 1:
        print(f"WARNING: {len(config.zones)} windows in the config, only "
              f"'{window_id}' is used (one window per system for now).")
    return BusSafetySystem(
        WindowMonitor(detector, sink, zone, window_id=window_id),
        DoorMonitor(NoVehicles(), DoorAlwaysClosed(), sink,
                    DangerZone(0, 0, 1, 1), (0.0, 0.0)),
    )


def run(frames, system, config, detector, sink, show=True, cv=None, trace=None):
    """Feed frames to the system. Returns (frame count, alerts, seconds).

    trace: an optional list; one (time, people, suspicious, alert) row is added
    per frame (suspicious and alert are 0 or 1).
    """
    zone = next(iter(config.zones.values()))
    count, alerts = 0, []
    started = monotonic()
    title = "Bus system - Q to quit"
    if show:
        cv.namedWindow(title, cv.WINDOW_NORMAL)
    for image, timestamp in frames:
        config.check_frame(image)
        sent = system.process(image, timestamp)
        alerts.extend(sent)
        count += 1
        if trace is not None:
            seen = detector.last_frame
            people = seen.persons if seen is not None else ()
            suspicious = any(person_is_suspicious(p, zone, DEFAULT_MIN_CONFIDENCE)
                             for p in people)
            trace.append((timestamp, len(people), int(suspicious), int(bool(sent))))
        if show:
            from run_window import draw_frame
            fps = count / max(0.001, monotonic() - started)
            view = image.copy()
            draw_frame(view, config, detector.last_frame, fps, sink, cv)
            cv.imshow(title, view)
            if cv.waitKey(1) & 0xff in (ord("q"), 27):
                break
    return count, alerts, monotonic() - started


def stretches(trace):
    """Groups of consecutive suspicious frames: [(first time, last time, frames)]."""
    found, start, last, n = [], None, None, 0
    for t, _, suspicious, _ in trace:
        if suspicious:
            start = t if start is None else start
            last, n = t, n + 1
        elif start is not None:
            found.append((start, last, n))
            start, n = None, 0
    if start is not None:
        found.append((start, last, n))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video path, or camera number")
    parser.add_argument("--config", default="config/window_zones.json")
    parser.add_argument("--no-show", action="store_true", help="no window (measurement)")
    parser.add_argument("--trace", help="write a CSV with one row per frame")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-person-conf", type=float, default=0.5)
    args = parser.parse_args()
    import cv2 as cv

    source = int(args.source) if args.source.isdecimal() else args.source
    config = WindowConfig.load(args.config)
    detector = CachedPoseDetector(YoloPoseDetector(
        weights=args.weights, device=args.device, imgsz=args.imgsz,
        min_person_confidence=args.min_person_conf))
    sink = WindowAlertSink()
    system = build_system(detector, sink, config)
    trace = [] if args.trace else None
    try:
        with OpenCVFrameSource(source, cv=cv) as camera:
            def frames():
                while (item := camera.read()) is not None:
                    yield item
            count, alerts, seconds = run(frames(), system, config, detector, sink,
                                         show=not args.no_show, cv=cv, trace=trace)
    finally:
        cv.destroyAllWindows()
    print(f"frames: {count}")
    print(f"alerts: {len(alerts)}")
    for alert in alerts:
        print(f"  t={alert.timestamp:.2f}s  {alert.source.value} {alert.level.value} {alert.key}")
    print(f"time: {seconds:.1f} s  ({count / max(seconds, 0.001):.1f} frames/s)")
    if trace is not None:
        import csv
        with open(args.trace, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "people", "suspicious", "alert"])
            writer.writerows((f"{t:.3f}", p, s, a) for t, p, s, a in trace)
        print(f"trace saved: {args.trace}")
        print("suspicious stretches (the rule's view, before persistence and cooldown):")
        for first, last, n in stretches(trace):
            print(f"  {first:.2f}s to {last:.2f}s  ({n} frames)")
        if not stretches(trace):
            print("  none")


if __name__ == "__main__":
    main()
