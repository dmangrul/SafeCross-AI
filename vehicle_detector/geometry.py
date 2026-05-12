"""Homography calibration and crosswalk geometry."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


Point = tuple[float, float]
FrameSize = tuple[int, int]


@dataclass(frozen=True)
class CrosswalkCalibration:
    """Map a clicked image-space crosswalk quadrilateral into a top-down rectangle."""

    image_points: tuple[Point, Point, Point, Point]
    world_size: Point = (12.0, 3.5)
    description: str = ""
    frame_size: FrameSize | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "CrosswalkCalibration":
        with Path(path).open() as file:
            values = json.load(file)

        image_points = tuple(tuple(point) for point in values["image_points"])
        if len(image_points) != 4:
            raise ValueError(f"{path} must contain exactly four image_points.")

        world_size = tuple(values.get("world_size", (12.0, 3.5)))
        if len(world_size) != 2:
            raise ValueError(f"{path} world_size must contain width and height.")

        raw_frame_size = values.get("frame_size")
        frame_size = (
            (int(raw_frame_size[0]), int(raw_frame_size[1]))
            if raw_frame_size and len(raw_frame_size) == 2
            else None
        )

        return cls(
            image_points=image_points,  # type: ignore[arg-type]
            world_size=(float(world_size[0]), float(world_size[1])),
            description=values.get("description", ""),
            frame_size=frame_size,
        )

    def for_frame_size(self, frame_size: FrameSize) -> "CrosswalkCalibration":
        """Return calibration points scaled from the saved frame into a new frame."""

        if self.frame_size is None or self.frame_size == frame_size:
            return self

        source_width, source_height = self.frame_size
        target_width, target_height = frame_size
        if source_width <= 0 or source_height <= 0 or target_width <= 0 or target_height <= 0:
            return self

        scale_x = target_width / source_width
        scale_y = target_height / source_height
        return CrosswalkCalibration(
            image_points=tuple(
                (point[0] * scale_x, point[1] * scale_y) for point in self.image_points
            ),  # type: ignore[arg-type]
            world_size=self.world_size,
            description=self.description,
            frame_size=frame_size,
        )

    @property
    def world_points(self) -> tuple[Point, Point, Point, Point]:
        width, height = self.world_size
        return ((0.0, 0.0), (width, 0.0), (width, height), (0.0, height))

    @property
    def image_to_world_matrix(self) -> np.ndarray:
        return cv2.getPerspectiveTransform(
            np.array(self.image_points, dtype=np.float32),
            np.array(self.world_points, dtype=np.float32),
        )

    @property
    def world_to_image_matrix(self) -> np.ndarray:
        return cv2.getPerspectiveTransform(
            np.array(self.world_points, dtype=np.float32),
            np.array(self.image_points, dtype=np.float32),
        )

    def image_to_world(self, point: Point) -> Point:
        return _perspective_transform_point(point, self.image_to_world_matrix)

    def world_to_image(self, point: Point) -> Point:
        return _perspective_transform_point(point, self.world_to_image_matrix)

    def contains_world(self, point: Point, margin: float = 0.0) -> bool:
        x, y = point
        width, height = self.world_size
        return -margin <= x <= width + margin and -margin <= y <= height + margin


def _perspective_transform_point(point: Point, matrix: np.ndarray) -> Point:
    values = np.array([[[point[0], point[1]]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(values, matrix)[0][0]
    return float(transformed[0]), float(transformed[1])
