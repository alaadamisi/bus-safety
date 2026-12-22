"""D4: find vehicles and keep a stable number for each one (YOLO tracking)."""
from __future__ import annotations

from typing import Any

from bus_safety.domain.models import BoundingBox, VehicleDetection, VehicleFrame

VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck


class YoloVehicleTracker:
    def __init__(self, model: Any = None, weights: str = "yolo11n.pt") -> None:
        if model is None:
            from ultralytics import YOLO  # imported here so tests run without it
            model = YOLO(weights)
        self._model = model

    def track(self, image: Any, timestamp: float) -> VehicleFrame:
        # persist=True keeps the same ids from one frame to the next
        result = self._model.track(image, persist=True, classes=VEHICLE_CLASSES,
                                   verbose=False)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:  # nothing is being tracked
            return VehicleFrame(timestamp=timestamp)

        vehicles = []
        for xyxy, track_id, conf, cls in zip(boxes.xyxy.tolist(), boxes.id.tolist(),
                                             boxes.conf.tolist(), boxes.cls.tolist()):
            x1, y1, x2, y2 = xyxy
            
            vehicles.append(VehicleDetection(
                track_id=int(track_id),
                box=BoundingBox(x1, y1, x2, y2),
                confidence=float(conf),
                kind=result.names[int(cls)],
            ))
        return VehicleFrame(timestamp=timestamp, vehicles=tuple(vehicles))
