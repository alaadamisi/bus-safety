r"""Run the whole door side on a video (D1, D3, D4, D7).

    .venv\Scripts\python.exe scripts\run_door.py door.mp4

Keys: d = open/close the door, q = quit. Settings: config\door.json
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2

from bus_safety.adapters.door_alerts import ScreenSoundSink
from bus_safety.adapters.door_button import ButtonDoorSignal
from bus_safety.adapters.door_config import load_door_config
from bus_safety.adapters.yolo_vehicle_tracker import YoloVehicleTracker
from bus_safety.application.door_cycle import DoorMonitor
from bus_safety.domain.door_monitor import DoorMonitorSchedule
from bus_safety.domain.models import VehicleFrame


class RememberingTracker:
    """Keeps the last result so the screen can draw the boxes."""

    def __init__(self, inner):
        self.inner = inner
        self.last = VehicleFrame(timestamp=0.0)

    def track(self, image, timestamp):
        self.last = self.inner.track(image, timestamp)
        return self.last


def draw(image, config, door, vehicles, sink, now):
    z = config.zone
    cv2.rectangle(image, (int(z.x1), int(z.y1)), (int(z.x2), int(z.y2)), (255, 0, 0), 2)
    px, py = (int(v) for v in config.door_point)
    cv2.circle(image, (px, py), 8, (255, 0, 0), -1)
    for v in vehicles:
        colour = sink.colour(v.track_id, now)
        b = v.box
        cv2.rectangle(image, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, 3)
        cv2.putText(image, f"{v.kind} #{v.track_id}", (int(b.x1), max(20, int(b.y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    cv2.putText(image, f"door: {door.state().value}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for row, alert in enumerate(sink.active(now)):
        cv2.putText(image, alert.message, (10, 70 + row * 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


def main(path):
    config = load_door_config(ROOT / "config" / "door.json")
    print("CONFIG PATH:", ROOT / "config" / "door.json")
    print("DANGER ZONE:", config.zone)
    video = cv2.VideoCapture(path)
    if not video.isOpened():
        sys.exit(f"cannot open video: {path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0

    door, sink = ButtonDoorSignal(), ScreenSoundSink()
    tracker = RememberingTracker(YoloVehicleTracker())
    monitor = DoorMonitor(tracker, door, sink, config.zone, config.door_point,
                          schedule=DoorMonitorSchedule(config.grace_seconds))
    frame_number = 0

    cv2.namedWindow("door", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("door", 960, 540)

    while True:
        ok, image = video.read()
        if not ok:
            break
        now = frame_number / fps  # video time, not laptop time
        frame_number += 1
        height, width = image.shape[:2]
        image = cv2.resize(image, (config.frame_width,
                                   round(height * config.frame_width / width)))
        tracker.last = VehicleFrame(timestamp=now)  # no old boxes when not watching
        monitor.process(image, now)
        draw(image, config, door, tracker.last.vehicles, sink, now)
        cv2.imshow("door", image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("d"):
            door.toggle()
        elif key == ord("q"):
            break
    video.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
