r"""Diagnose: for every processed frame, write what the pose model saw.

Run from the project root:
    .venv\Scripts\python.exe scripts\diag_video.py VIDEO --zone X1,Y1,X2,Y2 --every 3 --until 8 --out test_media\car1_diag.csv

One CSV row per person per frame: time, nose, left wrist, right wrist
(x, y, confidence; empty = not found) and `suspicious` (1 = the window rule
says out, 0 = not). Use it to see WHY an alert came late or did not come.

This is an experiment script, not product code.
"""
import argparse
import csv
import sys

sys.path.insert(0, "src")  # so that `bus_safety` is found when run from the project root

from bus_safety.adapters.pose_yolo import YoloPoseDetector
from bus_safety.adapters.video_source import read_video
from bus_safety.domain.window_rule import WindowZone, person_is_suspicious

HEADER = ["t", "person", "nose_x", "nose_y", "nose_c", "lw_x", "lw_y", "lw_c",
          "rw_x", "rw_y", "rw_c", "suspicious"]


def cells(point):
    return ["", "", ""] if point is None else [round(point.x), round(point.y), round(point.confidence, 2)]


def diagnose(video, zone, detector, every, until, out):
    rows = 0
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for image, t in read_video(video, every=every):
            if until is not None and t > until:
                break
            frame = detector.detect(image, t)
            if not frame.persons:
                writer.writerow([round(t, 2), "none"] + [""] * 9 + [0])
                rows += 1
            for person in frame.persons:
                writer.writerow([round(t, 2), person.person_id] + cells(person.head)
                                + cells(person.left_hand) + cells(person.right_hand)
                                + [int(person_is_suspicious(person, zone))])
                rows += 1
    print(f"rows written: {rows}  ->  {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--zone", required=True)
    parser.add_argument("--every", type=int, default=3)
    parser.add_argument("--until", type=float, default=None, help="stop after this video second")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    x1, y1, x2, y2 = (float(v) for v in args.zone.split(","))
    diagnose(args.video, WindowZone(x1, y1, x2, y2), YoloPoseDetector(),
             args.every, args.until, args.out)


if __name__ == "__main__":
    main()
