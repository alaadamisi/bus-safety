"""W6 - Alert cooldown (domain rule, pure Python).

After an alert for some key (e.g. one window), block repeated alerts for that
key for `seconds` seconds, so the driver is not spammed.
Time is passed in by the caller (never read from the system clock here),
so tests are exact and need no waiting.
"""
from dataclasses import dataclass, field


@dataclass
class AlertCooldown:
    seconds: float = 20.0
    _last_alert: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seconds <= 0:
            raise ValueError("seconds must be > 0")

    def try_alert(self, key: str, now: float) -> bool:
        """True = alert allowed now (and the cooldown starts). False = blocked."""
        last = self._last_alert.get(key)
        if last is not None:
            elapsed = now - last
            if 0 <= elapsed < self.seconds:
                return False  # still cooling down; do NOT extend the cooldown
        self._last_alert[key] = now
        return True

    def reset(self) -> None:
        self._last_alert.clear()
