"""Persistence rule (task W5): do not alert on a single glimpse.

An alert is confirmed only when the suspicion was present in at least
`required_hits` of the last `window_size` frames.

This module is pure domain code: no camera, no model, no clock, no libraries.
"""
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class PersistenceConfig:
    window_size: int = 8       # how many recent frames we look at
    required_hits: int = 5     # how many of them must be suspicious

    def __post_init__(self) -> None:
        if self.window_size < 1:
            raise ValueError("window_size must be at least 1")
        if not 1 <= self.required_hits <= self.window_size:
            raise ValueError("required_hits must be between 1 and window_size")


class PersistenceFilter:
    """Remembers the last N frames for ONE window (one filter per window)."""

    def __init__(self, config: PersistenceConfig | None = None) -> None:
        self._config = config or PersistenceConfig()
        self._recent: deque[bool] = deque(maxlen=self._config.window_size)

    def update(self, suspicious: bool) -> bool:
        """Feed one frame. Returns True when the suspicion is confirmed."""
        self._recent.append(bool(suspicious))
        return sum(self._recent) >= self._config.required_hits

    def reset(self) -> None:
        self._recent.clear()
