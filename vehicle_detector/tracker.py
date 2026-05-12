"""Vehicle tracking on top of the trained YOLO detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO


Point = tuple[float, float]
BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class TrackedVehicle:
    """One vehicle associated across frames by the tracker."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    xyxy: BBox
    ground_point_image: Point
    ground_point_world: Point | None = None


class VehicleTracker:
    """Warm YOLO tracker using Ultralytics ByteTrack or BoT-SORT."""

    def __init__(
        self,
        weights: str | Path,
        *,
        task: str = "detect",
        image_size: int = 640,
        confidence: float = 0.25,
        iou: float = 0.7,
        device: str | int | None = "cpu",
        tracker: str = "bytetrack.yaml",
    ) -> None:
        self.model = YOLO(str(weights), task=task)
        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.tracker = tracker

    def update(self, frame: Any) -> tuple[TrackedVehicle, ...]:
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return ()

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return ()

        xyxy = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        class_ids = boxes.cls.detach().cpu().tolist()
        track_ids = boxes.id.detach().cpu().tolist()

        return tuple(
            TrackedVehicle(
                track_id=int(track_id),
                class_id=int(class_id),
                class_name=self._class_name(int(class_id)),
                confidence=float(confidence),
                xyxy=tuple(float(value) for value in box),
                ground_point_image=_box_center(box),
            )
            for box, confidence, class_id, track_id in zip(
                xyxy, confidences, class_ids, track_ids, strict=True
            )
        )

    def _class_name(self, class_id: int) -> str:
        names = self.model.names
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)


def _box_center(box: list[float]) -> Point:
    x1, y1, x2, y2 = box
    return (float((x1 + x2) / 2.0), float((y1 + y2) / 2.0))
