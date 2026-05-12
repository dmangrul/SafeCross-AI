"""Warm-loaded vehicle detection API."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from ultralytics import YOLO

from .config import DEFAULT_CONFIG_PATH, VehicleDetectorConfig


@dataclass(frozen=True)
class Detection:
    """One parsed model detection."""

    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class PredictionResult:
    """Parsed detections for one image/frame."""

    source: str | None
    image_shape: tuple[int, int] | None
    detections: tuple[Detection, ...]


class VehicleDetector:
    """Vehicle detector with model weights kept warm in memory."""

    def __init__(
        self,
        weights: str | Path,
        *,
        task: str = "detect",
        image_size: int = 640,
        confidence: float = 0.25,
        iou: float = 0.7,
        device: str | int | None = None,
        half: bool | None = None,
        max_det: int | None = 300,
        warmup: bool = True,
    ) -> None:
        self.weights = str(weights)
        self.task = task
        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.half = half
        self.max_det = max_det
        self.model = YOLO(self.weights, task=self.task)

        if warmup:
            self.warmup()

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        *,
        weights: str | Path | None = None,
        device: str | int | None = None,
        warmup: bool = True,
    ) -> "VehicleDetector":
        config = VehicleDetectorConfig.from_yaml(config_path)
        predict = config.predict
        return cls(
            weights=weights or config.detector_weights,
            task=config.task,
            image_size=predict.image_size,
            confidence=predict.confidence,
            iou=predict.iou,
            device=device if device is not None else predict.device,
            half=predict.half,
            max_det=predict.max_det,
            warmup=warmup,
        )

    def warmup(self) -> None:
        """Run one small inference so startup cost is paid before the hot path."""

        image = Image.new("RGB", (self.image_size, self.image_size))
        self.predict_raw(image)

    def predict_raw(self, source: Any, **kwargs: Any) -> Any:
        """Return raw Ultralytics results for callers that need full control."""

        args = {
            "imgsz": self.image_size,
            "conf": self.confidence,
            "iou": self.iou,
            "save": False,
            "verbose": False,
        }
        if self.device is not None:
            args["device"] = self.device
        if self.half is not None:
            args["half"] = self.half
        if self.max_det is not None:
            args["max_det"] = self.max_det
        args.update(kwargs)
        return self.model.predict(source=source, **args)

    def predict(self, source: Any, **kwargs: Any) -> tuple[PredictionResult, ...]:
        """Run inference and return lightweight parsed detections."""

        results = self.predict_raw(source, **kwargs)
        return tuple(self._parse_result(result) for result in results)

    def _parse_result(self, result: Any) -> PredictionResult:
        boxes = result.boxes
        if boxes is None:
            detections: tuple[Detection, ...] = ()
        else:
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confidences = boxes.conf.detach().cpu().tolist()
            class_ids = boxes.cls.detach().cpu().tolist()
            detections = tuple(
                Detection(
                    class_id=int(class_id),
                    class_name=self._class_name(int(class_id)),
                    confidence=float(confidence),
                    xyxy=tuple(float(value) for value in box),
                )
                for box, confidence, class_id in zip(xyxy, confidences, class_ids, strict=True)
            )

        orig_shape = getattr(result, "orig_shape", None)
        image_shape = tuple(orig_shape) if orig_shape is not None else None
        return PredictionResult(
            source=getattr(result, "path", None),
            image_shape=image_shape,
            detections=detections,
        )

    def _class_name(self, class_id: int) -> str:
        names = self.model.names
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

