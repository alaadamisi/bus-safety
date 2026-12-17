"""Application cycle for the DOOR: image in, alerts (maybe) out.

Order of work for every camera frame (brief, section 6.2):
  1. is the door monitor active now?          (domain: door_monitor, D2)
     if not: do nothing, the tracker is not even called
  2. detect and track the vehicles             (port: VehicleTracker)
  3. for each vehicle:
       distance to the door point, closing speed, time to collision   (domain: approach, D5)
       inside the danger zone?                                         (domain: danger_zone)
       which level: none / warning / critical                          (domain: door_level, D6)
       first time for this vehicle at this level?                      (domain: door_dedup, D6)
  4. send the alert to screen and sound        (port: AlertSink)

This file only ORDERS the steps. The decisions live in the domain, and the
outside world is reached only through ports, so it is tested with fakes.

Known limit: the memory of a vehicle (speed history, alerts already sent) is
never cleared here. A vehicle the tracker loses for a moment must not alert
twice when it comes back. Clearing old vehicles is left for later.
"""
from __future__ import annotations

from typing import Any

from bus_safety.application.ports import AlertSink, DoorSignal, VehicleTracker
from bus_safety.domain.approach import (
    ApproachEstimator,
    distance_to_door,
    time_to_collision,
)
from bus_safety.domain.danger_zone import DangerZone
from bus_safety.domain.door_dedup import OncePerVehicleLevel
from bus_safety.domain.door_level import alert_level
from bus_safety.domain.door_monitor import DoorMonitorSchedule
from bus_safety.domain.models import Alert, AlertSource


class DoorMonitor:
    def __init__(self, tracker: VehicleTracker, door: DoorSignal, sink: AlertSink,
                 zone: DangerZone, door_point: tuple[float, float],
                 schedule: DoorMonitorSchedule | None = None,
                 estimator: ApproachEstimator | None = None,
                 dedup: OncePerVehicleLevel | None = None) -> None:
        self._tracker = tracker
        self._door = door
        self._sink = sink
        self._zone = zone
        self._door_point = door_point
        self._schedule = schedule or DoorMonitorSchedule()
        self._estimator = estimator or ApproachEstimator()
        self._dedup = dedup or OncePerVehicleLevel()

    def process(self, image: Any, timestamp: float) -> list[Alert]:
        """Handle one frame. Returns the alerts that were sent (maybe none)."""
        if not self._schedule.is_active(self._door.state(), timestamp):
            return []

        sent: list[Alert] = []
        frame = self._tracker.track(image, timestamp)
        for vehicle in frame.vehicles:
            distance = distance_to_door(vehicle.box, self._door_point)
            speed = self._estimator.update(vehicle.track_id, timestamp, distance)
            ttc = None if speed is None else time_to_collision(distance, speed)
            level = alert_level(self._zone.contains(vehicle.box), ttc)
            if self._dedup.try_alert(vehicle.track_id, level):
                alert = Alert(
                    source=AlertSource.DOOR,
                    level=level,
                    key=f"vehicle-{vehicle.track_id}",
                    message=f"Vehicle {vehicle.track_id} approaching the door ({level.value})",
                    timestamp=timestamp,
                )
                self._sink.emit(alert)
                sent.append(alert)
        return sent
