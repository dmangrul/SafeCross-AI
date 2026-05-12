"""Video utilities for conversion and deterministic simulation sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int


@dataclass(frozen=True)
class FrameSample:
    frame: np.ndarray
    source_frame_index: int
    timestamp_s: float


class VideoFrameSampler:
    """Read a video sequentially while emitting samples at a simulated FPS."""

    def __init__(
        self,
        path: str | Path,
        *,
        simulated_fps: float,
        start_s: float = 0.0,
        duration_s: float | None = None,
    ) -> None:
        self.path = Path(path)
        self.simulated_fps = simulated_fps
        self.start_s = start_s
        self.duration_s = duration_s
        self.capture = cv2.VideoCapture(str(self.path))
        if not self.capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.path}")

        self.info = VideoInfo(
            fps=float(self.capture.get(cv2.CAP_PROP_FPS) or 30.0),
            frame_count=int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            width=int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.sample_stride = max(1, int(round(self.info.fps / simulated_fps)))
        self.start_frame = max(0, int(round(start_s * self.info.fps)))
        self.max_samples = None if duration_s is None else int(round(duration_s * simulated_fps))
        self.total_samples = self._calculate_total_samples()
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self._next_source_frame = self.start_frame
        self._samples_emitted = 0

    def __iter__(self) -> "VideoFrameSampler":
        return self

    def __next__(self) -> FrameSample:
        if self.max_samples is not None and self._samples_emitted >= self.max_samples:
            raise StopIteration

        target_frame = self.start_frame + self._samples_emitted * self.sample_stride
        while self._next_source_frame < target_frame:
            if not self.capture.grab():
                raise StopIteration
            self._next_source_frame += 1

        ok, frame = self.capture.read()
        if not ok:
            raise StopIteration

        source_frame_index = self._next_source_frame
        timestamp_s = self._samples_emitted / self.simulated_fps
        self._next_source_frame += 1
        self._samples_emitted += 1
        return FrameSample(frame=frame, source_frame_index=source_frame_index, timestamp_s=timestamp_s)

    def release(self) -> None:
        self.capture.release()

    def _calculate_total_samples(self) -> int | None:
        if self.start_frame >= self.info.frame_count:
            return 0

        video_limited_samples = ((self.info.frame_count - 1 - self.start_frame) // self.sample_stride) + 1
        if self.max_samples is None:
            return video_limited_samples

        return min(self.max_samples, video_limited_samples)


def create_video_writer(path: str | Path, *, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, frame_size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video writer: {path}")
    return writer


def resize_to_width(frame: np.ndarray, width: int | None) -> np.ndarray:
    if width is None or frame.shape[1] == width:
        return frame
    scale = width / frame.shape[1]
    height = int(round(frame.shape[0] * scale))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
