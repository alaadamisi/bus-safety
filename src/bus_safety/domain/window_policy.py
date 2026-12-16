"""Window alert policy: combines W5 (persistence) and W6 (cooldown).

Per window: keep its own last-N-frames memory (PersistenceFilter).
Alert only if the rule is confirmed AND the window is not cooling down.
"""
from bus_safety.domain.cooldown import AlertCooldown
from bus_safety.domain.persistence import PersistenceConfig, PersistenceFilter


class WindowAlertPolicy:
    def __init__(self, persistence: PersistenceConfig | None = None,
                 cooldown_seconds: float = 20.0) -> None:
        self._config = persistence or PersistenceConfig()
        self._filters: dict[str, PersistenceFilter] = {}
        self._cooldown = AlertCooldown(seconds=cooldown_seconds)

    def update(self, window_id: str, suspicious: bool, now: float) -> bool:
        """Feed one frame's result for one window. True = alert the driver now."""
        f = self._filters.setdefault(window_id, PersistenceFilter(self._config))
        confirmed = f.update(suspicious)
        if not confirmed:
            return False
        return self._cooldown.try_alert(window_id, now)
