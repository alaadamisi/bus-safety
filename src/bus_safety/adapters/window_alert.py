"""W7: render and sound alerts already emitted by the application."""
from collections import deque
from time import monotonic
import sys

from bus_safety.domain.models import Alert, AlertLevel


def play_sound(alert):
    if sys.platform == "win32":
        import winsound
        # Async sound avoids blocking the frame processing loop.
        winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
    else:
        print("\a", end="", flush=True)  # terminal bell; platform dependent


class WindowAlertSink:
    def __init__(self, *, sound=play_sound, clock=monotonic, visible_seconds=3.0):
        self._sound, self._clock = sound, clock
        self._visible_seconds = visible_seconds
        self._recent = deque()
        self.count = 0

    def emit(self, alert: Alert) -> None:
        self.count += 1
        self._recent.append((self._clock(), alert))
        print(f"ALERT {alert.timestamp:.2f}s {alert.level.value}: {alert.message}",
              flush=True)
        try:
            self._sound(alert)
        except Exception as exc:
            print(f"Sound unavailable: {exc}", file=sys.stderr, flush=True)

    def active_alerts(self):
        now = self._clock()
        while self._recent and now - self._recent[0][0] >= self._visible_seconds:
            self._recent.popleft()
        return tuple(alert for _, alert in self._recent)

    def draw(self, image, cv):
        for i, alert in enumerate(self.active_alerts()):
            color = (0, 0, 255) if alert.level == AlertLevel.CRITICAL else (0, 220, 255)
            label = f"{alert.level.value.upper()}: {alert.message}"
            y = 48 + i * 30
            cv.putText(image, label, (12, y), cv.FONT_HERSHEY_SIMPLEX,
                       0.65, (0, 0, 0), 4, cv.LINE_AA)
            cv.putText(image, label, (12, y), cv.FONT_HERSHEY_SIMPLEX,
                       0.65, color, 2, cv.LINE_AA)
