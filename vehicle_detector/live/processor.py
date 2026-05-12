"""Live frame processing built from the simulator components."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from ..annotate import annotate_frame
from ..config import DEFAULT_CONFIG_PATH, VehicleDetectorConfig
from ..geometry import CrosswalkCalibration
from ..tracker import VehicleTracker
from ..trajectory import TrajectoryState, TrajectoryEstimator
from ..warning import WarningEngine, WarningState


@dataclass(frozen=True)
class WarningSettings:
    """Runtime warning sensitivity settings."""

    horizon_s: float = 4.0
    step_s: float = 0.1
    stop_speed: float = 1.0
    entry_speed: float = 1.0
    margin: float = 0.05
    grace_s: float = 1.5
    min_risky_frames: int = 3
    max_position_uncertainty: float | None = 2.0
    max_velocity_uncertainty: float | None = 5.0


@dataclass(frozen=True)
class TrajectorySettings:
    """Runtime trajectory smoothing settings."""

    use_kalman: bool = True
    max_history: int = 30
    min_velocity_samples: int = 3
    min_acceleration_samples: int = 8
    velocity_window: int = 8
    acceleration_window: int = 8
    stale_after_s: float = 2.0
    kalman_process_noise: float = 0.5
    kalman_measurement_noise: float = 0.2
    kalman_initial_position_uncertainty: float = 1.0
    kalman_initial_velocity_uncertainty: float = 10.0
    kalman_initial_acceleration_uncertainty: float = 25.0


@dataclass(frozen=True)
class LiveProcessingResult:
    """Annotated output and telemetry for one processed camera frame."""

    annotated_frame: np.ndarray
    warning: WarningState
    warning_settings: WarningSettings
    trajectory_settings: TrajectorySettings
    states: tuple[TrajectoryState, ...]
    timestamp_s: float
    source_frame_index: int
    processing_time_s: float

    @property
    def processing_fps(self) -> float:
        if self.processing_time_s <= 0:
            return 0.0
        return 1.0 / self.processing_time_s


class LiveProcessor:
    """Reusable live processing pipeline."""

    def __init__(
        self,
        *,
        calibration_path: str | Path,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        device: str | int | None = "cpu",
        tracker_config: str = "bytetrack.yaml",
        warning_settings: WarningSettings | None = None,
        trajectory_settings: TrajectorySettings | None = None,
    ) -> None:
        self.config = VehicleDetectorConfig.from_yaml(config_path)
        self.calibration_path = Path(calibration_path)
        self.calibration = CrosswalkCalibration.from_json(self.calibration_path)
        self.tracker = VehicleTracker(
            self.config.detector_weights,
            task=self.config.task,
            image_size=self.config.predict.image_size,
            confidence=self.config.predict.confidence,
            iou=self.config.predict.iou,
            device=device,
            tracker=tracker_config,
        )
        self.trajectory_settings = trajectory_settings or TrajectorySettings()
        self.estimator = TrajectoryEstimator(
            max_history=self.trajectory_settings.max_history,
            min_velocity_samples=self.trajectory_settings.min_velocity_samples,
            min_acceleration_samples=self.trajectory_settings.min_acceleration_samples,
            velocity_window=self.trajectory_settings.velocity_window,
            acceleration_window=self.trajectory_settings.acceleration_window,
            stale_after_s=self.trajectory_settings.stale_after_s,
            use_kalman=self.trajectory_settings.use_kalman,
            kalman_process_noise=self.trajectory_settings.kalman_process_noise,
            kalman_measurement_noise=self.trajectory_settings.kalman_measurement_noise,
            kalman_initial_position_uncertainty=self.trajectory_settings.kalman_initial_position_uncertainty,
            kalman_initial_velocity_uncertainty=self.trajectory_settings.kalman_initial_velocity_uncertainty,
            kalman_initial_acceleration_uncertainty=(
                self.trajectory_settings.kalman_initial_acceleration_uncertainty
            ),
        )
        self.warning_settings = warning_settings or WarningSettings()
        self.warning_engine = WarningEngine(
            self.calibration,
            horizon_s=self.warning_settings.horizon_s,
            step_s=self.warning_settings.step_s,
            stop_speed=self.warning_settings.stop_speed,
            entry_speed=self.warning_settings.entry_speed,
            margin=self.warning_settings.margin,
            grace_s=self.warning_settings.grace_s,
            min_risky_frames=self.warning_settings.min_risky_frames,
            max_position_uncertainty=self.warning_settings.max_position_uncertainty,
            max_velocity_uncertainty=self.warning_settings.max_velocity_uncertainty,
        )

    def process(self, frame: np.ndarray, *, timestamp_s: float, source_frame_index: int) -> LiveProcessingResult:
        started_at = perf_counter()
        height, width = frame.shape[:2]
        frame_calibration = self.calibration.for_frame_size((width, height))
        vehicles = tuple(
            replace(vehicle, ground_point_world=frame_calibration.image_to_world(vehicle.ground_point_image))
            for vehicle in self.tracker.update(frame)
        )
        states = self.estimator.update(vehicles, timestamp_s=timestamp_s)
        warning = self.warning_engine.update(states, timestamp_s=timestamp_s)
        annotated = annotate_frame(
            frame,
            calibration=frame_calibration,
            states=states,
            warning=warning,
            timestamp_s=timestamp_s,
            source_frame_index=source_frame_index,
        )
        return LiveProcessingResult(
            annotated_frame=annotated,
            warning=warning,
            warning_settings=self.warning_settings,
            trajectory_settings=self.trajectory_settings,
            states=states,
            timestamp_s=timestamp_s,
            source_frame_index=source_frame_index,
            processing_time_s=perf_counter() - started_at,
        )
