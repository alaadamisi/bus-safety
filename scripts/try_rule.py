r"""Experiment: model + window rule working together on photos.

Run from the project root:
    .venv\Scripts\python.exe scripts\try_rule.py test_media\w1.jpg test_media\w4.jpg

For each photo: run the pose model, turn its key points into a PersonPose
(the contract), ask the REAL rule `person_is_suspicious`, print the verdict,
and save <name>_rule.jpg with the window zone (red) and the verdict drawn.

The zone below was set by eye on w1.jpg. The photos were taken by hand, so
the window moves a little between photos: that is the known problem of a
moving camera, and it is visible in the result.

This is an experiment script, not part of the product code.
"""
import sys
import time

import cv2
from ultralytics import YOLO

sys.path.insert(0, "src")  # so that `bus_safety` is found when run from the project root

from bus_safety.domain.models import PersonPose, Point
from bus_safety.domain.window_rule import WindowZone, person_is_suspicious

ZONE = WindowZone(x1=40, y1=690, x2=1290, y2=1370)  # set by eye on w1.jpg
NOSE, L_WRIST, R_WRIST = 0, 9, 10                    # standard COCO key point numbers


def to_point(xy, conf):
    return Point(x=float(xy[0]), y=float(xy[1]), confidence=float(conf))


model = YOLO("yolo11n-pose.pt")

for path in sys.argv[1:]:
    start = time.time()
    result = model(path, imgsz=640, verbose=False)[0]
    seconds = time.time() - start

    image = result.plot()
    cv2.rectangle(image, (int(ZONE.x1), int(ZONE.y1)), (int(ZONE.x2), int(ZONE.y2)),
                  (0, 0, 255), 8)

    print(f"\n{path}: {len(result.boxes)} person(s), {seconds:.2f} s")
    for i in range(len(result.boxes)):
        xy = result.keypoints.xy[i].tolist()
        conf = result.keypoints.conf[i].tolist()
        person = PersonPose(
            head=to_point(xy[NOSE], conf[NOSE]),
            left_hand=to_point(xy[L_WRIST], conf[L_WRIST]),
            right_hand=to_point(xy[R_WRIST], conf[R_WRIST]),
        )
        verdict = person_is_suspicious(person, ZONE)
        label = "SUSPICIOUS" if verdict else "not suspicious"
        print(f"  person {i + 1}: {label}")
        cv2.putText(image, label, (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 4,
                    (0, 0, 255) if verdict else (0, 160, 0), 10)

    cv2.imwrite(path.rsplit(".", 1)[0] + "_rule.jpg", image)

print("\ndone")
