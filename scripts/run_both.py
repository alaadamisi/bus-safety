r"""Run the WHOLE bus system with BOTH real models: window video + door video.

Run from the project root (one command, on one line):
    .venv\Scripts\python.exe scripts\run_both.py --window-source test_media\window_1939.mp4 --window-config config\window_1939.json --door-source test_media\door_1942.mp4 --door-config config\door.json --door-open-at 4.5 --no-show --alerts test_media\alerts_both.csv

What is real here:   both videos, the pose model (window), the vehicle model
                     (door), all the rules, both alert sinks.
What is NOT real:    * the door button: the door state comes from --door-open-at
                       / --door-close-at (video seconds you saw in the video).
                     * the two videos were filmed SEPARATELY. Here they are
                       played together frame by frame as if they were two
                       cameras of the same bus at the same moment. That is a
                       simulation of the integration, not a bus test.

How the two videos are paired:
  * frame 1 with frame 1, frame 2 with frame 2, and so on (index, not time).
    Both clips must have the same frame rate (the clips in test_media are 30 fps).
  * the clock is the WINDOW video's time, and the door cycle uses it too.
  * the run stops when the SHORTER video ends.

Limits:
  * one window only (the first in the config), as in run_bus.py.
  * the door zone is in pixels after resizing to the door config's frame_width,
    so use the config that fits the door video's camera position.
  * two models in memory at once: on a laptop with ~4 GB RAM this is tight.
    The speed number depends on the laptop: write the device name next to it.
Measurement / demo script, not product code.
"""
import argparse
import csv
import sys
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bus_safety.adapters.door_alerts import beep
from bus_safety.adapters.door_config import load_door_config
from bus_safety.adapters.pose_yolo import CachedPoseDetector, YoloPoseDetector
from bus_safety.adapters.window_alert import WindowAlertSink
from bus_safety.adapters.window_camera import OpenCVFrameSource
from bus_safety.adapters.window_config import WindowConfig
from bus_safety.adapters.yolo_vehicle_tracker import YoloVehicleTracker
from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.door_monitor import DoorMonitorSchedule
from run_door_video import CollectingSink, ScriptedDoor


class AlertLog:
    """Wraps a sink: passes every alert on, and keeps a copy for the report."""

    def __init__(self, inner, log):
        self._inner, self._log = inner, log

    def emit(self, alert):
        self._log.append(alert)
        self._inner.emit(alert)

    def __getattr__(self, name):          # the window sink has extra methods
        return getattr(self._inner, name)


def build_system(pose_detector, window_sink, vehicle_tracker, door_sink, window_config,
                 door_config, door):
    """The whole system: first window of its config + the door with its own config."""
    window_id, zone = next(iter(window_config.zones.items()))
    if len(window_config.zones) > 1:
        print(f"WARNING: {len(window_config.zones)} windows in the config, only "
              f"'{window_id}' is used (one window per system for now).")
    return BusSafetySystem(
        WindowMonitor(pose_detector, window_sink, zone, window_id=window_id),
        DoorMonitor(vehicle_tracker, door, door_sink, door_config.zone,
                    door_config.door_point,
                    schedule=DoorMonitorSchedule(door_config.grace_seconds)),
    )


def run(window_frames, door_frames, system, window_config, door_config, door, cv):
    """Pair the two videos frame by frame. Returns the number of pairs handled."""
    count = 0
    for (window_image, timestamp), door_item in zip(window_frames, door_frames):
        door_image, _ = door_item
        window_config.check_frame(window_image)
        height, width = door_image.shape[:2]
        door_image = cv.resize(
            door_image, (door_config.frame_width,
                         round(height * door_config.frame_width / width)))
        door.now = timestamp
        system.process(window_image, timestamp, door_image=door_image)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--window-source", required=True, help="window video path")
    parser.add_argument("--window-config", required=True)
    parser.add_argument("--door-source", required=True, help="door video path")
    parser.add_argument("--door-config", default="config/door.json")
    parser.add_argument("--door-open-at", type=float, default=0.0)
    parser.add_argument("--door-close-at", type=float, default=None)
    parser.add_argument("--no-show", action="store_true", help="no sound")
    parser.add_argument("--alerts", help="write a CSV with every alert (t, source, level, key)")
    parser.add_argument("--pose-weights", default="yolo11n-pose.pt")
    parser.add_argument("--vehicle-weights", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-person-conf", type=float, default=0.5)
    args = parser.parse_args()
    import cv2 as cv

    window_config = WindowConfig.load(args.window_config)
    door_config = load_door_config(args.door_config)
    door = ScriptedDoor(args.door_open_at, args.door_close_at)
    log = []
    window_sink = AlertLog(WindowAlertSink(), log)
    door_sink = AlertLog(CollectingSink(
        play=(lambda level: None) if args.no_show else beep), log)
    detector = CachedPoseDetector(YoloPoseDetector(
        weights=args.pose_weights, device=args.device, imgsz=args.imgsz,
        min_person_confidence=args.min_person_conf))
    tracker = YoloVehicleTracker(weights=args.vehicle_weights)
    system = build_system(detector, window_sink, tracker, door_sink,
                          window_config, door_config, door)
    started = monotonic()
    try:
        with OpenCVFrameSource(args.window_source, cv=cv) as window_cam, \
                OpenCVFrameSource(args.door_source, cv=cv) as door_cam:
            def frames(camera):
                while (item := camera.read()) is not None:
                    yield item
            count = run(frames(window_cam), frames(door_cam), system,
                        window_config, door_config, door, cv)
    finally:
        cv.destroyAllWindows()
    seconds = monotonic() - started
    print(f"frame pairs: {count}  (the run stops when the shorter video ends)")
    print(f"alerts: {len(log)}")
    for alert in log:
        print(f"  t={alert.timestamp:.2f}s  {alert.source.value} {alert.level.value} {alert.key}")
    print(f"time: {seconds:.1f} s  ({count / max(seconds, 0.001):.1f} pairs/s)  "
          f"<- write the device name next to this number")
    if args.alerts:
        with open(args.alerts, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t", "source", "level", "key"])
            writer.writerows((f"{a.timestamp:.3f}", a.source.value, a.level.value, a.key)
                             for a in log)
        print(f"alerts saved: {args.alerts}")


if __name__ == "__main__":
    main()
