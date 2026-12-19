"""Adapter: an AlertSink that prints to the terminal.

For running a video and reading the result. The real screen and the sound
are other adapters, written later.
"""
from __future__ import annotations

from bus_safety.domain.models import Alert


class ConsoleSink:
    def emit(self, alert: Alert) -> None:
        print(
            f"t={alert.timestamp:7.2f}s  {alert.source.name:<6} "
            f"{alert.level.name:<8} {alert.message}"
        )
