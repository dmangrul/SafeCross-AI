"""Configuration helpers for the SafeCross vehicle detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


DEFAULT_CONFIG_PATH = Path("configs/vehicle_detector.yaml")
YOLOVariant = Literal["n", "s", "m", "l", "x"]


@dataclass
class TrainingConfig:
    """Settings passed directly to Ultralytics training."""

    data_yaml: str
    epochs: int = 100
    batch_size: int = 16
    image_size: int = 640
    output_dir: str = "runs/vehicle_detector"
    run_name: str = "train"
    device: str | int | None = None
    workers: int = 8
    patience: int = 50
    cache: bool = False
    weights: str | None = None
    extra_args: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.data_yaml:
            raise ValueError("TrainingConfig requires data_yaml.")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TrainingConfig":
        data = dict(values)

        _rename(data, "data", "data_yaml")
        _rename(data, "yaml_path", "data_yaml")
        _rename(data, "batch", "batch_size")
        _rename(data, "imgsz", "image_size")
        _rename(data, "project", "output_dir")
        _rename(data, "name", "run_name")

        known_fields = cls.__dataclass_fields__.keys()
        known_values = {key: data.pop(key) for key in list(data.keys()) if key in known_fields}
        extra_args = known_values.pop("extra_args", {}) or {}
        extra_args.update(data)
        return cls(**known_values, extra_args=extra_args)

    def to_ultralytics_args(self) -> dict[str, Any]:
        args = {
            "data": _resolve_path(self.data_yaml),
            "epochs": self.epochs,
            "batch": self.batch_size,
            "imgsz": self.image_size,
            "project": _resolve_path(self.output_dir),
            "name": self.run_name,
            "workers": self.workers,
            "patience": self.patience,
            "cache": self.cache,
        }
        if self.device is not None:
            args["device"] = self.device
        args.update(self.extra_args)
        return args


@dataclass
class PredictConfig:
    """Default runtime inference settings."""

    weights: str | None = None
    image_size: int = 640
    confidence: float = 0.25
    iou: float = 0.7
    device: str | int | None = None
    half: bool | None = None
    max_det: int | None = 300
    save: bool = False
    output_dir: str = "runs/vehicle_detector"
    run_name: str = "predict"
    verbose: bool = False
    extra_args: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, values: dict[str, Any] | None) -> "PredictConfig":
        data = dict(values or {})

        _rename(data, "imgsz", "image_size")
        _rename(data, "conf", "confidence")
        _rename(data, "project", "output_dir")
        _rename(data, "name", "run_name")

        known_fields = cls.__dataclass_fields__.keys()
        known_values = {key: data.pop(key) for key in list(data.keys()) if key in known_fields}
        extra_args = known_values.pop("extra_args", {}) or {}
        extra_args.update(data)
        return cls(**known_values, extra_args=extra_args)

    def to_ultralytics_args(self) -> dict[str, Any]:
        args = {
            "imgsz": self.image_size,
            "conf": self.confidence,
            "iou": self.iou,
            "save": self.save,
            "verbose": self.verbose,
        }
        if self.device is not None:
            args["device"] = self.device
        if self.half is not None:
            args["half"] = self.half
        if self.max_det is not None:
            args["max_det"] = self.max_det
        if self.save:
            args["project"] = _resolve_path(self.output_dir)
            args["name"] = self.run_name
        args.update(self.extra_args)
        return args


@dataclass
class VehicleDetectorConfig:
    """Top-level config for training and warm inference."""

    variant: YOLOVariant = "n"
    pretrained: bool = True
    task: str = "detect"
    weights: str | None = None
    training: TrainingConfig | None = None
    predict: PredictConfig = field(default_factory=PredictConfig)

    def __post_init__(self) -> None:
        if self.variant not in {"n", "s", "m", "l", "x"}:
            raise ValueError("YOLO variant must be one of: n, s, m, l, x.")

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "VehicleDetectorConfig":
        with Path(path).open() as yaml_file:
            values = yaml.safe_load(yaml_file) or {}
        return cls.from_dict(values)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "VehicleDetectorConfig":
        data = dict(values)
        data_config = data.pop("data", {}) or {}
        training_config = data.pop("training", None)
        predict_config = data.pop("predict", data.pop("prediction", None))

        if training_config is None and data_config:
            training_config = {}
        if training_config is not None:
            training_config = dict(training_config)
            if data_config and "data_yaml" not in training_config:
                training_config["data_yaml"] = (
                    data_config.get("data_yaml")
                    or data_config.get("yaml_path")
                    or data_config.get("path")
                )

        return cls(
            variant=data.pop("variant", "n"),
            pretrained=data.pop("pretrained", True),
            task=data.pop("task", "detect"),
            weights=data.pop("weights", None),
            training=TrainingConfig.from_dict(training_config) if training_config is not None else None,
            predict=PredictConfig.from_dict(predict_config),
        )

    @property
    def base_model_ref(self) -> str:
        suffix = "pt" if self.pretrained else "yaml"
        return f"yolo11{self.variant}.{suffix}"

    @property
    def training_model_ref(self) -> str:
        if self.training and self.training.weights:
            return _resolve_model_path_or_ref(self.training.weights)
        return self.base_model_ref

    @property
    def detector_weights(self) -> str:
        weights = self.predict.weights or self.weights
        if weights:
            return _resolve_model_path_or_ref(weights)
        return self.base_model_ref


def _rename(values: dict[str, Any], old: str, new: str) -> None:
    if old in values and new not in values:
        values[new] = values.pop(old)


def _resolve_path(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _resolve_model_path_or_ref(value: str) -> str:
    path = Path(value).expanduser()
    if len(path.parts) == 1 and not path.is_absolute():
        return value
    return str(path.resolve())

