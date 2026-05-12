"""Draw simulation overlays."""

from __future__ import annotations

from math import hypot

import cv2
import numpy as np

from .geometry import CrosswalkCalibration, Point
from .trajectory import TrajectoryState
from .warning import RiskPrediction, WarningState


GREEN = (80, 220, 80)
RED = (40, 40, 235)
YELLOW = (40, 210, 240)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (235, 150, 40)
SAFE_PATH = (230, 190, 70)


def annotate_frame(
    frame: np.ndarray,
    *,
    calibration: CrosswalkCalibration,
    states: tuple[TrajectoryState, ...],
    warning: WarningState,
    timestamp_s: float,
    source_frame_index: int,
) -> np.ndarray:
    output = frame.copy()
    risk_by_id = {risk.track_id: risk for risk in warning.risks}
    prediction_by_id = {prediction.track_id: prediction for prediction in warning.predictions}
    _draw_crosswalk(output, calibration)

    for state in states:
        track_id = state.vehicle.track_id
        risk = risk_by_id.get(track_id)
        prediction = risk or prediction_by_id.get(track_id)
        _draw_track(output, state, risk, prediction, calibration)

    _draw_status(output, warning, timestamp_s, source_frame_index)
    return output


def _draw_crosswalk(frame: np.ndarray, calibration: CrosswalkCalibration) -> None:
    polygon = np.array(calibration.image_points, dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [polygon], (0, 180, 255))
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
    cv2.polylines(frame, [polygon], isClosed=True, color=YELLOW, thickness=3, lineType=cv2.LINE_AA)


def _draw_track(
    frame: np.ndarray,
    state: TrajectoryState,
    risk: RiskPrediction | None,
    prediction: RiskPrediction | None,
    calibration: CrosswalkCalibration,
) -> None:
    color = RED if risk and risk.risky else GREEN
    x1, y1, x2, y2 = (int(round(value)) for value in state.vehicle.xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    _draw_point(frame, state.vehicle.ground_point_image, color)

    label = f"#{state.vehicle.track_id} {state.vehicle.class_name} {state.vehicle.confidence:.2f}"
    if state.speed is not None:
        label += f" v={state.speed:.1f}"
    if state.acceleration is not None:
        label += f" a={hypot(*state.acceleration):.1f}"
    if risk and risk.risky and risk.time_to_entry_s is not None:
        label += f" CROSS {risk.time_to_entry_s:.1f}s"
    _draw_label(frame, label, (x1, max(18, y1 - 8)), color)

    if len(state.image_history) >= 2:
        points = [_as_int_point(point) for point in state.image_history]
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, BLUE, 2, cv2.LINE_AA)

    if prediction and prediction.predicted_points:
        path_color = color if prediction.risky else SAFE_PATH
        image_points = [_as_int_point(calibration.world_to_image(point)) for point in prediction.predicted_points]
        if len(image_points) >= 2:
            cv2.polylines(frame, [np.array(image_points, dtype=np.int32)], False, path_color, 2, cv2.LINE_AA)
        for point in image_points[::3]:
            cv2.circle(frame, point, 3, path_color, -1, lineType=cv2.LINE_AA)


def _draw_status(
    frame: np.ndarray,
    warning: WarningState,
    timestamp_s: float,
    source_frame_index: int,
) -> None:
    status = "WARNING ACTIVE" if warning.active else "monitoring"
    color = RED if warning.active else GREEN
    if warning.active:
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), RED, 8)

    text = f"{status} | t={timestamp_s:.2f}s | source_frame={source_frame_index}"
    cv2.rectangle(frame, (18, 18), (760, 72), BLACK, -1)
    cv2.putText(frame, text, (32, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


def _draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    x, y = origin
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    x = max(0, min(x, frame.shape[1] - width - 10))
    y = max(height + baseline + 8, min(y, frame.shape[0] - 6))
    cv2.rectangle(frame, (x, y - height - baseline - 6), (x + width + 8, y + 4), BLACK, -1)
    cv2.putText(frame, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


def _draw_point(frame: np.ndarray, point: Point, color: tuple[int, int, int]) -> None:
    cv2.circle(frame, _as_int_point(point), 5, color, -1, lineType=cv2.LINE_AA)


def _as_int_point(point: Point) -> tuple[int, int]:
    return int(round(point[0])), int(round(point[1]))
