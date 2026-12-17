r"""First experiment: does the pose model see a person in a photo?

Run from the project root:
    .venv\Scripts\python.exe scripts\try_pose.py test_media\w1.jpg

This is an experiment script, not part of the product code.
"""
import sys
import time

from ultralytics import YOLO

NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

path = sys.argv[1]
model = YOLO("yolo11n-pose.pt")

start = time.time()
result = model(path, imgsz=640, verbose=False)[0]
seconds = time.time() - start

print(f"time: {seconds:.2f} s")
print(f"people found: {len(result.boxes)}")

if result.keypoints is not None:
    for i in range(len(result.boxes)):
        print(f"--- person {i + 1} ---")
        xy = result.keypoints.xy[i].tolist()
        conf = result.keypoints.conf[i].tolist()
        for name, (x, y), c in zip(NAMES, xy, conf):
            print(f"{name:15s} x={x:7.1f} y={y:7.1f} conf={c:.2f}")

out = path.rsplit(".", 1)[0] + "_out.jpg"
result.save(filename=out)
print(f"saved: {out}")
