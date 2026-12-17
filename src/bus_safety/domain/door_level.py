"""D6 (part 1): which alert level does ONE vehicle deserve right now?

From the task brief (section 6.2, step 5):
  - inside the danger zone AND approaching            -> WARNING
  - and it will arrive in LESS than 3 seconds         -> CRITICAL

"Less than 3" is read literally: a TTC of exactly 3.0 s is still WARNING.
The 3.0 limit is provisional until measured on real videos.
One alert per vehicle per level (no repeating) is part 2, not done here.
"""
from __future__ import annotations

from bus_safety.domain.models import AlertLevel

CRITICAL_TTC_SECONDS = 3.0  # provisional, to be measured


def alert_level(in_danger_zone: bool, ttc: float | None,
                critical_ttc: float = CRITICAL_TTC_SECONDS) -> AlertLevel | None:
    """The level for one vehicle, or None for no alert.

    ttc is the result of time_to_collision(): None means "not coming closer".
    """
    if ttc is not None and ttc < 0:
        raise ValueError("ttc must be >= 0 or None")
    if not in_danger_zone:
        return None
    if ttc is None:
        return None
    if ttc < critical_ttc:
        return AlertLevel.CRITICAL
    return AlertLevel.WARNING
