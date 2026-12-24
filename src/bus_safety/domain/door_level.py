"""D6 (part 1): which alert level does ONE vehicle deserve right now?

From the task brief (section 6.2, step 5):
  - inside the danger zone AND approaching            -> WARNING
  - and it will arrive in LESS than 3 seconds         -> CRITICAL

Decision (24 Dec, Alaa): a WARNING also needs the vehicle to be LESS than
10 seconds away. The brief has no such limit. Why we added it: a detection box
jitters by a pixel or two, so a parked car also looks as if it "approaches",
very slowly. In door video 1942 the old rule gave four warnings, for vehicles
34 to 168 seconds away. With the limit the same recording gives none.

"Less than" is read literally for both limits: a TTC of exactly 3.0 s is still
WARNING, and a TTC of exactly 10.0 s gives no alert.
Both limits are provisional until measured on real videos.
One alert per vehicle per level (no repeating) is part 2, not done here.
"""
from __future__ import annotations

from bus_safety.domain.models import AlertLevel

CRITICAL_TTC_SECONDS = 3.0  # provisional, to be measured
WARNING_TTC_SECONDS = 10.0  # provisional, to be measured


def alert_level(in_danger_zone: bool, ttc: float | None,
                critical_ttc: float = CRITICAL_TTC_SECONDS,
                warning_ttc: float = WARNING_TTC_SECONDS) -> AlertLevel | None:
    """The level for one vehicle, or None for no alert.

    ttc is the result of time_to_collision(): None means "not coming closer".
    """
    if ttc is not None and ttc < 0:
        raise ValueError("ttc must be >= 0 or None")
    if warning_ttc < critical_ttc:
        raise ValueError("warning_ttc must be >= critical_ttc")
    if not in_danger_zone:
        return None
    if ttc is None:
        return None
    if ttc < critical_ttc:
        return AlertLevel.CRITICAL
    if ttc < warning_ttc:
        return AlertLevel.WARNING
    return None  # approaching, but too far away in time to bother the driver
