r"""Run the whole bus system on a video file and print the alerts.

Run from the project root:
    .venv\Scripts\python.exe scripts\run_video.py VIDEO --zone X1,Y1,X2,Y2

  --zone         the window zone in pixels of the video image (required).
  --every N      process one frame out of N (default 1 = all). Faster, but a
                 short event can be missed: say so in the report.
  --first-frame  save the first frame with the zone drawn in red, so you can
                 CHECK the zone before trusting the result.

Only the WINDOW is real here. The door is not connected yet: it gets a door
that is always closed, so it never alerts.

Time is VIDEO time (frame number / fps), not the laptop clock.
This is a script for experiments and measurement, not product code.
"""
import argparse
import sys
import time

import cv2

sys.path.insert(0, "src")  # so that `bus_safety` is found when run from the project root

from bus_safety.adapters.console_sink import ConsoleSink
from bus_safety.adapters.pose_yolo import YoloPoseDetector
from bus_safety.adapters.video_source import read_video
from bus_safety.application.bus_system import BusSafetySystem
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.application.video_runner import run_frames
from bus_safety.application.window_cycle import WindowMonitor
from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.door_monitor import DoorState
from bus_safety.domain.models import VehicleFrame
from bus_safety.domain.window_rule import WindowZone


class NoVehicles:
    """Stand-in for the door model, until it exists."""
    def track(self, image, timestamp):
        return VehicleFrame(timestamp=timestamp, vehicles=())


class DoorAlwaysClosed:
    def state(self):
        return DoorState.CLOSED


def parse_zone(text):
    x1, y1, x2, y2 = (float(v) for v in text.split(","))
    return WindowZone(x1, y1, x2, y2)


def save_first_frame(video, zone, path):
    image, _ = next(read_video(video))
    cv2.rectangle(image, (int(zone.x1), int(zone.y1)), (int(zone.x2), int(zone.y2)),
                  (0, 0, 255), 4)
    cv2.imwrite(path, image)
    print(f"first frame saved: {path}  (size {image.shape[1]}x{image.shape[0]})")


def run(video, zone, detector, every=1):
    sink = ConsoleSink()
    system = BusSafetySystem(
        WindowMonitor(detector, sink, zone),
        DoorMonitor(NoVehicles(), DoorAlwaysClosed(), sink,
                    DangerZone(0, 0, 1, 1), (0.0, 0.0)),
    )
    started = time.perf_counter()
    result = run_frames(system, read_video(video, every=every))
    seconds = time.perf_counter() - started
    print(f"frames processed: {result.frames}")
    print(f"alerts: {len(result.alerts)}")
    print(f"time: {seconds:.1f} s  ({result.frames / seconds:.1f} frames/s)" if seconds > 0 else "time: ~0 s")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--zone", required=True, help="X1,Y1,X2,Y2 in pixels")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--first-frame", dest="first_frame")
    args = parser.parse_args()
    zone = parse_zone(args.zone)
    if args.first_frame:
        save_first_frame(args.video, zone, args.first_frame)
    run(args.video, zone, YoloPoseDetector(), every=args.every)


if __name__ == "__main__":
    main()
