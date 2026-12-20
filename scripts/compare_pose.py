r"""Experiment: Samer's ORIGINAL pose file vs our shared one, on the same photos.

Run from the project root:
    .venv\Scripts\python.exe scripts\compare_pose.py test_media\o1.jpg test_media\o9.jpg

For each photo it prints how many people each version reports, and the
confidence of nose / left wrist / right wrist for each person.

  SAMER = his yolo_pose.py as he sent it (model default person limit 0.25)
  OURS  = pose_yolo.py (person limit 0.5)

His file is NOT in the project any more. This script loads it from his folder.
Change SAMER_FILE if the folder is somewhere else. Experiment only, not product code.
"""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from bus_safety.adapters.pose_yolo import YoloPoseDetector as OurDetector

SAMER_FILE = Path(r"C:\Users\DELL\Desktop\Samer_Final_Ready (1)"
                  r"\src\bus_safety\adapters\yolo_pose.py")


def load_samer():
    spec = importlib.util.spec_from_file_location("samer_yolo_pose", SAMER_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.YoloPoseDetector("yolo11n-pose.pt", device="cpu")


def describe(frame):
    if not frame.persons:
        return ["  no person"]
    lines = []
    for i, p in enumerate(frame.persons):
        def c(point):
            return f"{point.confidence:.2f}" if point else "none"
        lines.append(f"  person {i}: nose {c(p.head)}  left wrist {c(p.left_hand)}"
                     f"  right wrist {c(p.right_hand)}")
    return lines


def main():
    photos = sys.argv[1:]
    if not photos:
        sys.exit("give one or more photos")
    samer, ours = load_samer(), OurDetector(device="cpu")
    for path in photos:
        image = cv2.imread(path)
        if image is None:
            print(f"{path}: cannot read")
            continue
        print(path)
        for name, detector in (("SAMER", samer), ("OURS ", ours)):
            frame = detector.detect(image, 0.0)
            print(f" {name}: {len(frame.persons)} person(s)")
            for line in describe(frame):
                print(line)
        print()


if __name__ == "__main__":
    main()
