r"""Experiment: does the pose model see a person in each photo?

Run from the project root, with one or more photos:
    .venv\Scripts\python.exe scripts\try_pose.py test_media\w1.jpg test_media\w2.jpg

Prints one short line per person: how sure the model is about the nose
and the wrists. A key point with confidence below 0.5 is NOT trusted by
the window rule (window_rule.py). Saves <name>_out.jpg with the points drawn.

This is an experiment script, not part of the product code.
"""
import sys
import time

from ultralytics import YOLO

NOSE, L_WRIST, R_WRIST = 0, 9, 10   # standard COCO key point numbers
TRUST = 0.5                          # same provisional limit as window_rule.py

model = YOLO("yolo11n-pose.pt")

for path in sys.argv[1:]:
    start = time.time()
    result = model(path, imgsz=640, verbose=False)[0]
    seconds = time.time() - start
    count = len(result.boxes)
    print(f"\n{path}: {count} person(s), {seconds:.2f} s")
    if result.keypoints is not None:
        for i in range(count):
            conf = result.keypoints.conf[i].tolist()
            def mark(c):
                return f"{c:.2f} {'OK' if c >= TRUST else 'ignored'}"
            print(f"  nose: {mark(conf[NOSE])} | "
                  f"left wrist: {mark(conf[L_WRIST])} | "
                  f"right wrist: {mark(conf[R_WRIST])}")
    result.save(filename=path.rsplit(".", 1)[0] + "_out.jpg")
print("\ndone")
