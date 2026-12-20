"""W1: OpenCV source with video-time timestamps and explicit camera errors."""
from math import isfinite
from time import monotonic


class OpenCVFrameSource:
    def __init__(self, source, *, cv=None, clock=monotonic):
        if cv is None:
            import cv2 as cv
        self._cv, self._clock = cv, clock
        self._live = isinstance(source, int)
        self._capture = cv.VideoCapture(source)
        if not self._capture.isOpened():
            self.close()
            raise RuntimeError(f"Cannot open source: {source}")
        self._fps = self._capture.get(cv.CAP_PROP_FPS)
        if not self._live and (not isfinite(self._fps) or self._fps <= 0):
            self.close()
            raise RuntimeError("Video has no valid FPS; re-encode it first")
        self._index = 0
        self._start = clock()

    def read(self):
        ok, image = self._capture.read()
        if not ok or image is None:
            if self._live:
                raise RuntimeError("Camera frame unavailable; monitoring stopped")
            return None
        timestamp = (self._clock() - self._start if self._live
                     else self._index / self._fps)
        self._index += 1
        return image, timestamp

    def close(self):
        self._capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
