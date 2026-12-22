r"""Run the DOOR side on a video, with the real vehicle model, and save what happened.

Run from the project root:
    .venv\Scripts\python.exe scripts\run_door_video.py --source test_media\door_1941.mp4 --config config\door_1941.json --door-open-at 3.7 --no-show --trace test_media\trace_door_1941.csv

What is real here:   the video, the vehicle model (YOLO, Abdullah), the door
                     cycle and its rules (ours), the alert sink (Abdullah).
What is NOT real:    the door button. Nobody presses a key: the door state comes
                     from --door-open-at / --door-close-at (video seconds), which
                     you take from what you saw in the video.

  --door-open-at T   the door is open from second T (default 0 = open from the start)
  --door-close-at T  the door is closed from second T (default: never closes)
  --no-show          no window, no sound: use it for measurement
  --trace FILE.csv   one row per frame: time, door, vehicles seen, vehicles in
                     the danger zone, alert level sent on this frame (or empty)
  --boxes FILE.csv   one row per vehicle per frame: time, id, kind, confidence,
                     box in pixels after resizing. Lets you draw the boxes on the
                     video afterwards and see WHICH vehicle got an alert.

Limits:
  * the danger zone and door point in the config are in pixels AFTER resizing
    to frame_width. A zone made for one camera position does not fit another:
    use one config per video setup, and say so in the report.
  * time is VIDEO time (frame number / fps).
  * the first run downloads the vehicle weights (yolo11n.pt) if they are missing.
  * speed numbers depend on the laptop: always write the device name next to them.
Measurement script, not product code.
"""
import argparse
import csv
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bus_safety.adapters.door_alerts import ScreenSoundSink, beep
from bus_safety.adapters.door_config import load_door_config
from bus_safety.adapters.window_camera import OpenCVFrameSource
from bus_safety.adapters.yolo_vehicle_tracker import YoloVehicleTracker
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.domain.door_monitor import DoorMonitorSchedule, DoorState
from bus_safety.domain.models import VehicleFrame


class ScriptedDoor:
    """DoorSignal whose state follows the video time, set by the loop (see run)."""

    def __init__(self, open_at=0.0, close_at=None):
        self.open_at, self.close_at, self.now = open_at, close_at, 0.0

    def state(self):
        if self.now < self.open_at:
            return DoorState.CLOSED
        if self.close_at is not None and self.now >= self.close_at:
            return DoorState.CLOSED
        return DoorState.OPEN


class CollectingSink(ScreenSoundSink):
    """The screen/sound sink that also keeps every alert and prints it."""

    def __init__(self, play):
        super().__init__(play=play)
        self.alerts = []

    def emit(self, alert):
        super().emit(alert)
        self.alerts.append(alert)
        print(f"ALERT t={alert.timestamp:.2f}s {alert.level.value} {alert.key}: {alert.message}")


class RememberingTracker:
    """Keeps the last result, so the screen can draw the boxes and the trace can count them."""

    def __init__(self, inner):
        self.inner = inner
        self.last = VehicleFrame(timestamp=0.0)

    def track(self, image, timestamp):
        self.last = self.inner.track(image, timestamp)
        return self.last


def run(frames, monitor, door, tracker, config, sink, cv, show=False, trace=None, boxes=None):
    """Feed frames to the door cycle. Returns (frame count, seconds)."""
    count, started = 0, monotonic()
    if show:
        cv.namedWindow("door", cv.WINDOW_NORMAL)
    for image, timestamp in frames:
        height, width = image.shape[:2]
        image = cv.resize(image, (config.frame_width, round(height * config.frame_width / width)))
        door.now = timestamp
        tracker.last = VehicleFrame(timestamp=timestamp)   # no old boxes when not watching
        before = len(sink.alerts)
        monitor.process(image, timestamp)
        count += 1
        sent = sink.alerts[before:]
        if trace is not None:
            vehicles = tracker.last.vehicles
            in_zone = sum(1 for v in vehicles if config.zone.contains(v.box))
            trace.append((timestamp, door.state().value, len(vehicles), in_zone,
                          sent[-1].level.value if sent else ""))
        if boxes is not None:
            for v in tracker.last.vehicles:
                b = v.box
                boxes.append((timestamp, v.track_id, v.kind, v.confidence, b.x1, b.y1, b.x2, b.y2))
        if show:
            from run_door import draw
            draw(image, config, door, tracker.last.vehicles, sink, timestamp)
            cv.imshow("door", image)
            if cv.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    return count, monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="video path")
    parser.add_argument("--config", default="config/door.json")
    parser.add_argument("--door-open-at", type=float, default=0.0)
    parser.add_argument("--door-close-at", type=float, default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--trace", help="write a CSV with one row per frame")
    parser.add_argument("--boxes", help="write a CSV with one row per vehicle per frame")
    parser.add_argument("--weights", default="yolo11n.pt")
    args = parser.parse_args()
    import cv2 as cv

    config = load_door_config(args.config)
    door = ScriptedDoor(args.door_open_at, args.door_close_at)
    sink = CollectingSink(play=(lambda level: None) if args.no_show else beep)
    tracker = RememberingTracker(YoloVehicleTracker(weights=args.weights))
    monitor = DoorMonitor(tracker, door, sink, config.zone, config.door_point,
                          schedule=DoorMonitorSchedule(config.grace_seconds))
    trace = [] if args.trace else None
    boxes = [] if args.boxes else None
    try:
        with OpenCVFrameSource(args.source, cv=cv) as camera:
            def frames():
                while (item := camera.read()) is not None:
                    yield item
            count, seconds = run(frames(), monitor, door, tracker, config, sink, cv,
                                 show=not args.no_show, trace=trace, boxes=boxes)
    finally:
        cv.destroyAllWindows()
    print(f"frames: {count}")
    print(f"alerts: {len(sink.alerts)}")
    for alert in sink.alerts:
        print(f"  t={alert.timestamp:.2f}s  {alert.level.value} {alert.key}")
    print(f"time: {seconds:.1f} s  ({count / max(seconds, 0.001):.1f} frames/s)  "
          f"<- write the device name next to this number")
    if trace is not None:
        with open(args.trace, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "door", "vehicles", "in_zone", "alert"])
            writer.writerows((f"{t:.3f}", d, v, z, a) for t, d, v, z, a in trace)
        print(f"trace saved: {args.trace}")
    if boxes is not None:
        with open(args.boxes, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "id", "kind", "conf", "x1", "y1", "x2", "y2"])
            writer.writerows((f"{t:.3f}", i, k, f"{c:.2f}", f"{a:.0f}", f"{b:.0f}", f"{d:.0f}", f"{e:.0f}")
                             for t, i, k, c, a, b, d, e in boxes)
        print(f"boxes saved: {args.boxes}")


if __name__ == "__main__":
    main()
