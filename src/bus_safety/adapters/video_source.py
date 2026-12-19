"""Read a video file frame by frame: yields (image, timestamp_seconds).

Adapter: it talks to the outside world (a file, through OpenCV). The rest of
the system only sees (image, timestamp) pairs, see video_runner.run_frames.

Timestamp = frame number / fps. We do NOT use the clock of the computer, so a
slow machine gives the same times as a fast one, and the alerts can be
compared with the event sheet by video time.

Known limits:
  * a phone video with a variable frame rate gets slightly wrong times.
  * `every` skips frames to go faster; the timestamps stay the real ones.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2


def read_video(path: str | Path, every: int = 1) -> Iterator[tuple[Any, float]]:
    if every < 1:
        raise ValueError("every must be 1 or more")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            raise ValueError(f"video has no valid fps: {path}")
        index = 0
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if index % every == 0:
                yield image, index / fps
            index += 1
    finally:
        capture.release()
