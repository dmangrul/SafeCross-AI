"""SafeCross vehicle detector package."""

from .config import DEFAULT_CONFIG_PATH, PredictConfig, TrainingConfig, VehicleDetectorConfig
from .labels import MIO_TCD_LOCALIZATION_CLASSES, VEHICLE_CLASSES

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "Detection",
    "MIO_TCD_LOCALIZATION_CLASSES",
    "PredictConfig",
    "PredictionResult",
    "TrainingConfig",
    "VEHICLE_CLASSES",
    "VehicleDetector",
    "VehicleDetectorConfig",
    "VehicleTracker",
    "export_mio_tcd_yolo",
]


def __getattr__(name: str):
    if name in {"Detection", "PredictionResult", "VehicleDetector"}:
        from .detector import Detection, PredictionResult, VehicleDetector

        exports = {
            "Detection": Detection,
            "PredictionResult": PredictionResult,
            "VehicleDetector": VehicleDetector,
        }
        return exports[name]

    if name == "export_mio_tcd_yolo":
        from .export_mio_tcd import export_mio_tcd_yolo

        return export_mio_tcd_yolo

    if name == "VehicleTracker":
        from .tracker import VehicleTracker

        return VehicleTracker

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
