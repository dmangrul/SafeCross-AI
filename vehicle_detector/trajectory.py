"""Track history and image/world-plane kinematics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot

import numpy as np

from .tracker import Point, TrackedVehicle


@dataclass(frozen=True)
class TrajectoryState:
    """Current kinematic estimate for one tracked vehicle."""

    vehicle: TrackedVehicle
    timestamp_s: float
    position: Point
    velocity: Point | None
    acceleration: Point | None
    speed: float | None
    world_history: tuple[Point, ...]
    image_history: tuple[Point, ...]
    measurement_position: Point | None = None
    position_uncertainty: float | None = None
    velocity_uncertainty: float | None = None
    history_count: int = 0
    estimator: str = "finite_difference"


@dataclass
class _KalmanTrack:
    state: np.ndarray
    covariance: np.ndarray
    last_timestamp_s: float


class TrajectoryEstimator:
    """Maintain short per-track histories and estimate velocity/acceleration."""

    def __init__(
        self,
        *,
        max_history: int = 20,
        min_velocity_samples: int = 2,
        min_acceleration_samples: int = 4,
        velocity_window: int = 5,
        acceleration_window: int = 5,
        stale_after_s: float = 2.0,
        use_kalman: bool = False,
        kalman_process_noise: float = 0.5,
        kalman_measurement_noise: float = 0.2,
        kalman_initial_position_uncertainty: float = 1.0,
        kalman_initial_velocity_uncertainty: float = 10.0,
        kalman_initial_acceleration_uncertainty: float = 25.0,
    ) -> None:
        self.max_history = max_history
        self.min_velocity_samples = min_velocity_samples
        self.min_acceleration_samples = min_acceleration_samples
        self.velocity_window = max(1, velocity_window)
        self.acceleration_window = max(1, acceleration_window)
        self.stale_after_s = stale_after_s
        self.use_kalman = use_kalman
        self.kalman_process_noise = max(1e-9, kalman_process_noise)
        self.kalman_measurement_noise = max(1e-9, kalman_measurement_noise)
        self.kalman_initial_position_uncertainty = max(1e-9, kalman_initial_position_uncertainty)
        self.kalman_initial_velocity_uncertainty = max(1e-9, kalman_initial_velocity_uncertainty)
        self.kalman_initial_acceleration_uncertainty = max(1e-9, kalman_initial_acceleration_uncertainty)
        self._history: dict[int, deque[tuple[float, Point, Point]]] = {}
        self._kalman_tracks: dict[int, _KalmanTrack] = {}

    def update(
        self,
        vehicles: tuple[TrackedVehicle, ...],
        *,
        timestamp_s: float,
    ) -> tuple[TrajectoryState, ...]:
        active_ids = {vehicle.track_id for vehicle in vehicles}
        states = []

        for vehicle in vehicles:
            if vehicle.ground_point_world is None:
                continue

            history = self._history.setdefault(vehicle.track_id, deque(maxlen=self.max_history))
            history.append((timestamp_s, vehicle.ground_point_world, vehicle.ground_point_image))
            if self.use_kalman:
                (
                    position,
                    velocity,
                    acceleration,
                    position_uncertainty,
                    velocity_uncertainty,
                ) = self._estimate_kalman(
                    vehicle.track_id,
                    vehicle.ground_point_world,
                    timestamp_s,
                    history_count=len(history),
                )
                estimator = "kalman_constant_acceleration"
            else:
                position = vehicle.ground_point_world
                velocity = self._estimate_velocity(history)
                acceleration = self._estimate_acceleration(history)
                position_uncertainty = None
                velocity_uncertainty = None
                estimator = "finite_difference"
            speed = hypot(*velocity) if velocity is not None else None

            states.append(
                TrajectoryState(
                    vehicle=vehicle,
                    timestamp_s=timestamp_s,
                    position=position,
                    velocity=velocity,
                    acceleration=acceleration,
                    speed=speed,
                    world_history=tuple(point for _, point, _ in history),
                    image_history=tuple(point for _, _, point in history),
                    measurement_position=vehicle.ground_point_world,
                    position_uncertainty=position_uncertainty,
                    velocity_uncertainty=velocity_uncertainty,
                    history_count=len(history),
                    estimator=estimator,
                )
            )

        self._drop_stale(active_ids, timestamp_s)
        return tuple(states)

    def _drop_stale(self, active_ids: set[int], timestamp_s: float) -> None:
        for track_id in list(self._history):
            if track_id in active_ids:
                continue
            last_seen_s = self._history[track_id][-1][0]
            if timestamp_s - last_seen_s > self.stale_after_s:
                del self._history[track_id]
                self._kalman_tracks.pop(track_id, None)

    def _estimate_kalman(
        self,
        track_id: int,
        measurement: Point,
        timestamp_s: float,
        *,
        history_count: int,
    ) -> tuple[Point, Point | None, Point | None, float, float]:
        track = self._kalman_tracks.get(track_id)
        if track is None:
            state = np.array([[measurement[0]], [measurement[1]], [0.0], [0.0], [0.0], [0.0]], dtype=float)
            covariance = np.diag(
                [
                    self.kalman_initial_position_uncertainty,
                    self.kalman_initial_position_uncertainty,
                    self.kalman_initial_velocity_uncertainty,
                    self.kalman_initial_velocity_uncertainty,
                    self.kalman_initial_acceleration_uncertainty,
                    self.kalman_initial_acceleration_uncertainty,
                ]
            ).astype(float)
            track = _KalmanTrack(state=state, covariance=covariance, last_timestamp_s=timestamp_s)
            self._kalman_tracks[track_id] = track

        dt = max(1e-3, timestamp_s - track.last_timestamp_s)
        dt2 = dt * dt
        transition = np.array(
            [
                [1.0, 0.0, dt, 0.0, 0.5 * dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, 0.5 * dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        process_noise = self._constant_acceleration_process_noise(dt)
        predicted_state = transition @ track.state
        predicted_covariance = transition @ track.covariance @ transition.T + process_noise

        measurement_matrix = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        measurement_covariance = np.eye(2, dtype=float) * self.kalman_measurement_noise
        measured = np.array([[measurement[0]], [measurement[1]]], dtype=float)
        innovation = measured - measurement_matrix @ predicted_state
        innovation_covariance = measurement_matrix @ predicted_covariance @ measurement_matrix.T + measurement_covariance
        kalman_gain = predicted_covariance @ measurement_matrix.T @ np.linalg.inv(innovation_covariance)
        updated_state = predicted_state + kalman_gain @ innovation
        identity = np.eye(6, dtype=float)
        updated_covariance = (identity - kalman_gain @ measurement_matrix) @ predicted_covariance

        track.state = updated_state
        track.covariance = updated_covariance
        track.last_timestamp_s = timestamp_s

        position = (float(updated_state[0, 0]), float(updated_state[1, 0]))
        velocity = (
            (float(updated_state[2, 0]), float(updated_state[3, 0]))
            if history_count >= self.min_velocity_samples
            else None
        )
        acceleration = (
            (float(updated_state[4, 0]), float(updated_state[5, 0]))
            if history_count >= self.min_acceleration_samples
            else None
        )
        position_uncertainty = float((updated_covariance[0, 0] + updated_covariance[1, 1]) ** 0.5)
        velocity_uncertainty = float((updated_covariance[2, 2] + updated_covariance[3, 3]) ** 0.5)
        return position, velocity, acceleration, position_uncertainty, velocity_uncertainty

    def _constant_acceleration_process_noise(self, dt: float) -> np.ndarray:
        q = self.kalman_process_noise
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        dt5 = dt4 * dt

        axis_noise = q * np.array(
            [
                [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                [dt3 / 6.0, dt2 / 2.0, dt],
            ],
            dtype=float,
        )
        process_noise = np.zeros((6, 6), dtype=float)
        for indices in ((0, 2, 4), (1, 3, 5)):
            for row, state_row in enumerate(indices):
                for col, state_col in enumerate(indices):
                    process_noise[state_row, state_col] = axis_noise[row, col]
        return process_noise

    def _estimate_velocity(self, history: deque[tuple[float, Point, Point]]) -> Point | None:
        if len(history) < self.min_velocity_samples:
            return None

        velocities = []
        entries = list(history)
        for (t0, p0, _), (t1, p1, _) in zip(entries, entries[1:], strict=False):
            dt = t1 - t0
            if dt <= 0:
                continue
            velocities.append(((p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt))

        if not velocities:
            return None
        return _mean(velocities[-self.velocity_window :])

    def _estimate_acceleration(self, history: deque[tuple[float, Point, Point]]) -> Point | None:
        if len(history) < self.min_acceleration_samples:
            return None

        velocity_samples = []
        entries = list(history)
        for (t0, p0, _), (t1, p1, _) in zip(entries, entries[1:], strict=False):
            dt = t1 - t0
            if dt <= 0:
                continue
            velocity_samples.append((t1, ((p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt)))

        accelerations = []
        for (t0, v0), (t1, v1) in zip(velocity_samples, velocity_samples[1:], strict=False):
            dt = t1 - t0
            if dt <= 0:
                continue
            accelerations.append(((v1[0] - v0[0]) / dt, (v1[1] - v0[1]) / dt))

        if not accelerations:
            return None
        return _mean(accelerations[-self.acceleration_window :])


def _mean(points: list[Point]) -> Point:
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )
