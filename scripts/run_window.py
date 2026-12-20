"""Local demonstration of the window adapters with Alaa's WindowMonitor."""
import argparse
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bus_safety.adapters.window_alert import WindowAlertSink
from bus_safety.adapters.window_camera import OpenCVFrameSource
from bus_safety.adapters.window_config import WindowConfig, calibrate
from bus_safety.adapters.pose_yolo import CachedPoseDetector, YoloPoseDetector
from bus_safety.application.window_cycle import WindowMonitor


def draw_frame(image, config, pose_frame, fps, sink, cv):
    for key, zone in config.zones.items():
        a, b = (int(zone.x1), int(zone.y1)), (int(zone.x2), int(zone.y2))
        cv.rectangle(image, a, b, (255, 180, 0), 2)
        cv.putText(image, key, a, cv.FONT_HERSHEY_SIMPLEX, .65, (255, 180, 0), 2)
    for person in pose_frame.persons:
        for label, point in (("head", person.head), ("L", person.left_hand),
                             ("R", person.right_hand)):
            if point is None:
                continue
            xy = (round(point.x), round(point.y))
            cv.circle(image, xy, 5, (0, 255, 0), -1)
            cv.putText(image, f"{label} {point.confidence:.2f}", xy,
                       cv.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
    cv.putText(image, f"Processing FPS: {fps:.1f}", (12, 22),
               cv.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    sink.draw(image, cv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--config", default="config/window_zones.json")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--windows", type=int, default=1, help="Strips to calibrate")
    parser.add_argument("--weights", default="yolo11n-pose.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-person-conf", type=float, default=0.5,
                        help="Drop people the model is less sure of (provisional 0.5)")
    args = parser.parse_args()
    import cv2 as cv

    source = int(args.source) if args.source.isdecimal() else args.source
    try:
        with OpenCVFrameSource(source, cv=cv) as camera:
            current = camera.read()
            if current is None:
                raise RuntimeError("Source contains no frames")
            if args.calibrate:
                config = calibrate(current[0], args.windows, cv)
                config.save(args.config)
                print(f"Saved calibration: {args.config}")
                return
            config = WindowConfig.load(args.config)
            config.check_frame(current[0])
            detector = CachedPoseDetector(YoloPoseDetector(
                weights=args.weights, device=args.device, imgsz=args.imgsz,
                min_person_confidence=args.min_person_conf))
            sink = WindowAlertSink()
            monitors = [WindowMonitor(detector, sink, zone, window_id=key)
                        for key, zone in config.zones.items()]
            cv.namedWindow("Window monitor - Q to quit", cv.WINDOW_NORMAL)
            start = monotonic()
            count = 0
            while current is not None:
                image, timestamp = current
                config.check_frame(image)
                for monitor in monitors:
                    monitor.process(image, timestamp)
                count += 1
                fps = count / max(0.001, monotonic() - start)
                view = image.copy()
                draw_frame(view, config, detector.last_frame, fps, sink, cv)
                cv.imshow("Window monitor - Q to quit", view)
                if cv.waitKey(1) & 0xff in (ord("q"), 27):
                    break
                current = camera.read()
            print(f"Frames: {count}; alerts: {sink.count}; "
                  f"processing FPS: {count / max(.001, monotonic()-start):.2f}")
    finally:
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
