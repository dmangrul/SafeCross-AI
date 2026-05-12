"""Crosswalk-entry prediction and warning state."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from .geometry import CrosswalkCalibration, Point
from .trajectory import TrajectoryState


@dataclass(frozen=True)
class RiskPrediction:
    """Prediction result for one track."""

    track_id: int
    risky: bool
    time_to_entry_s: float | None
    predicted_points: tuple[Point, ...]
    reason: str


@dataclass(frozen=True)
class WarningState:
    """Global warning state for a frame."""

    active: bool
    risks: tuple[RiskPrediction, ...]
    predictions: tuple[RiskPrediction, ...] = ()


class WarningEngine:
    """Predict whether tracked vehicles will enter the configured crosswalk."""

    def __init__(
        self,
        calibration: CrosswalkCalibration,
        *,
        horizon_s: float = 4.0,
        step_s: float = 0.1,
        stop_speed: float = 1.0,
        entry_speed: float = 1.0,
        margin: float = 0.05,
        grace_s: float = 1.5,
        min_risky_frames: int = 3,
        max_position_uncertainty: float | None = None,
        max_velocity_uncertainty: float | None = None,
    ) -> None:
        self.calibration = calibration
        self.horizon_s = horizon_s
        self.step_s = step_s
        self.stop_speed = stop_speed
        self.entry_speed = entry_speed
        self.margin = margin
        self.grace_s = grace_s
        self.min_risky_frames = max(1, min_risky_frames)
        self.max_position_uncertainty = max_position_uncertainty
        self.max_velocity_uncertainty = max_velocity_uncertainty
        self._last_risk_s: float | None = None
        self._consecutive_risk_frames = 0

    def update(self, states: tuple[TrajectoryState, ...], *, timestamp_s: float) -> WarningState:
        predictions = tuple(self.predict(state) for state in states)
        risks = tuple(prediction for prediction in predictions if prediction.risky)
        if risks:
            self._consecutive_risk_frames += 1
            active = self._consecutive_risk_frames >= self.min_risky_frames
            if active:
                self._last_risk_s = timestamp_s
            return WarningState(active=active, risks=risks if active else (), predictions=predictions)

        self._consecutive_risk_frames = 0
        active = self._last_risk_s is not None and timestamp_s - self._last_risk_s <= self.grace_s
        return WarningState(active=active, risks=(), predictions=predictions)

    def predict(self, state: TrajectoryState) -> RiskPrediction:
        if self.calibration.contains_world(state.position, margin=self.margin):
            return RiskPrediction(
                track_id=state.vehicle.track_id,
                risky=True,
                time_to_entry_s=0.0,
                predicted_points=(state.position,),
                reason="inside_crosswalk",
            )

        if state.velocity is None:
            return RiskPrediction(
                track_id=state.vehicle.track_id,
                risky=False,
                time_to_entry_s=None,
                predicted_points=(),
                reason="insufficient_history",
            )

        acceleration = state.acceleration or (0.0, 0.0)
        predicted_points = []
        t = self.step_s
        while t <= self.horizon_s + 1e-9:
            point = (
                state.position[0] + state.velocity[0] * t + 0.5 * acceleration[0] * t * t,
                state.position[1] + state.velocity[1] * t + 0.5 * acceleration[1] * t * t,
            )
            velocity_at_t = (
                state.velocity[0] + acceleration[0] * t,
                state.velocity[1] + acceleration[1] * t,
            )
            speed_at_t = hypot(*velocity_at_t)
            predicted_points.append(point)

            if speed_at_t < self.stop_speed:
                return RiskPrediction(
                    track_id=state.vehicle.track_id,
                    risky=False,
                    time_to_entry_s=None,
                    predicted_points=tuple(predicted_points),
                    reason="predicted_stop_before_crosswalk",
                )

            if self.calibration.contains_world(point, margin=self.margin):
                uncertainty_reason = self._uncertainty_reason(state)
                if speed_at_t >= self.entry_speed and uncertainty_reason:
                    return RiskPrediction(
                        track_id=state.vehicle.track_id,
                        risky=False,
                        time_to_entry_s=t,
                        predicted_points=tuple(predicted_points),
                        reason=uncertainty_reason,
                    )
                return RiskPrediction(
                    track_id=state.vehicle.track_id,
                    risky=speed_at_t >= self.entry_speed,
                    time_to_entry_s=t,
                    predicted_points=tuple(predicted_points),
                    reason="predicted_entry"
                    if speed_at_t >= self.entry_speed
                    else "entry_below_speed_threshold",
                )

            t += self.step_s

        return RiskPrediction(
            track_id=state.vehicle.track_id,
            risky=False,
            time_to_entry_s=None,
            predicted_points=tuple(predicted_points),
            reason="no_entry_within_horizon",
        )

    def _uncertainty_reason(self, state: TrajectoryState) -> str | None:
        if (
            self.max_position_uncertainty is not None
            and state.position_uncertainty is not None
            and state.position_uncertainty > self.max_position_uncertainty
        ):
            return "position_uncertainty_too_high"

        if (
            self.max_velocity_uncertainty is not None
            and state.velocity_uncertainty is not None
            and state.velocity_uncertainty > self.max_velocity_uncertainty
        ):
            return "velocity_uncertainty_too_high"

        return None
