"""OpenCV camera helpers for live SafeCross operation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import sleep, time

import cv2


@dataclass(frozen=True)
class CameraProbeResult:
    """Basic camera availability information."""

    index: int
    opened: bool
    read_ok: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    snapshot_path: str | None = None


def open_camera(index: int, *, width: int | None = None, height: int | None = None) -> cv2.VideoCapture:
    """Open a macOS camera using AVFoundation when available."""

    capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)

    if width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def probe_cameras(
    *,
    max_index: int = 6,
    snapshot_dir: str | Path | None = None,
    warmup_reads: int = 10,
) -> tuple[CameraProbeResult, ...]:
    """Try camera indices and optionally write one snapshot per readable camera."""

    output_dir = Path(snapshot_dir) if snapshot_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for index in range(max_index + 1):
        capture = open_camera(index)
        if not capture.isOpened():
            results.append(CameraProbeResult(index=index, opened=False))
            capture.release()
            continue

        frame = None
        read_ok = False
        for _ in range(warmup_reads):
            read_ok, frame = capture.read()
            if read_ok and frame is not None and frame.size:
                break
            sleep(0.03)

        snapshot_path = None
        if read_ok and frame is not None and output_dir:
            path = output_dir / f"camera_{index}.jpg"
            cv2.imwrite(str(path), frame)
            snapshot_path = str(path)

        results.append(
            CameraProbeResult(
                index=index,
                opened=True,
                read_ok=read_ok,
                width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                fps=float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
                snapshot_path=snapshot_path,
            )
        )
        capture.release()

    return tuple(results)


class CameraCapture:
    """Small blocking camera reader used by Qt workers."""

    def __init__(self, index: int, *, width: int | None = None, height: int | None = None) -> None:
        self.index = index
        self.capture = open_camera(index, width=width, height=height)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera index {index}.")
        self.started_at = time()
        self.frame_index = 0

    @property
    def width(self) -> int:
        return int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def fps(self) -> float:
        return float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)

    def read(self):
        ok, frame = self.capture.read()
        if not ok or frame is None or not frame.size:
            return None

        self.frame_index += 1
        return frame, self.frame_index, time() - self.started_at

    def release(self) -> None:
        self.capture.release()

