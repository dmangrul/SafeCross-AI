"""Run the vehicle detector/tracker/predictor on a sample video and write overlays."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from .annotate import annotate_frame
from .config import DEFAULT_CONFIG_PATH, VehicleDetectorConfig
from .geometry import CrosswalkCalibration
from .tracker import VehicleTracker
from .trajectory import TrajectoryEstimator
from .video import VideoFrameSampler, create_video_writer
from .warning import WarningEngine


def run_simulation(
    *,
    source: str | Path,
    output: str | Path,
    calibration_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    simulated_fps: float = 5.0,
    start_s: float = 0.0,
    duration_s: float | None = 20.0,
    device: str | int | None = "cpu",
    tracker_config: str = "bytetrack.yaml",
    show_progress: bool = True,
) -> Path:
    config = VehicleDetectorConfig.from_yaml(config_path)
    calibration = CrosswalkCalibration.from_json(calibration_path)
    tracker = VehicleTracker(
        config.detector_weights,
        task=config.task,
        image_size=config.predict.image_size,
        confidence=config.predict.confidence,
        iou=config.predict.iou,
        device=device,
        tracker=tracker_config,
    )
    estimator = TrajectoryEstimator()
    warning_engine = WarningEngine(calibration)
    sampler = VideoFrameSampler(
        source,
        simulated_fps=simulated_fps,
        start_s=start_s,
        duration_s=duration_s,
    )
    writer = None
    output = Path(output)
    frame_count = 0
    warning_frames = 0
    risky_track_ids: set[int] = set()
    progress = ProgressBar(sampler.total_samples, enabled=show_progress)

    try:
        for sample in sampler:
            vehicles = tuple(
                replace(vehicle, ground_point_world=calibration.image_to_world(vehicle.ground_point_image))
                for vehicle in tracker.update(sample.frame)
            )
            states = estimator.update(vehicles, timestamp_s=sample.timestamp_s)
            warning = warning_engine.update(states, timestamp_s=sample.timestamp_s)
            if warning.active:
                warning_frames += 1
            for risk in warning.risks:
                risky_track_ids.add(risk.track_id)

            annotated = annotate_frame(
                sample.frame,
                calibration=calibration,
                states=states,
                warning=warning,
                timestamp_s=sample.timestamp_s,
                source_frame_index=sample.source_frame_index,
            )
            if writer is None:
                writer = create_video_writer(
                    output,
                    fps=simulated_fps,
                    frame_size=(annotated.shape[1], annotated.shape[0]),
                )
            writer.write(annotated)
            frame_count += 1
            progress.update(frame_count)
    finally:
        progress.finish(frame_count)
        sampler.release()
        if writer is not None:
            writer.release()

    if writer is None:
        raise RuntimeError(f"No frames were written for {source}.")

    summary = {
        "source": str(source),
        "output": str(output),
        "calibration": str(calibration_path),
        "simulated_fps": simulated_fps,
        "start_s": start_s,
        "duration_s": duration_s,
        "frames_processed": frame_count,
        "frames_expected": sampler.total_samples,
        "warning_frames": warning_frames,
        "risky_track_ids": sorted(risky_track_ids),
    }
    summary_path = output.with_suffix(".summary.json")
    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--output", default=None)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--fps", type=float, default=5.0)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracker", default="bytetrack.yaml")
    parser.add_argument("--no-progress", action="store_true", help="Disable terminal progress output.")
    args = parser.parse_args(argv)

    source = Path(args.source)
    output = (
        Path(args.output)
        if args.output
        else Path("simulation_outputs") / f"{source.stem}_sim_{int(args.fps)}fps.mp4"
    )
    run_simulation(
        source=source,
        output=output,
        calibration_path=args.calibration,
        config_path=args.config,
        simulated_fps=args.fps,
        start_s=args.start_s,
        duration_s=args.duration_s,
        device=args.device,
        tracker_config=args.tracker,
        show_progress=not args.no_progress,
    )
    return 0


class ProgressBar:
    """Small stderr progress bar for long simulation runs."""

    def __init__(self, total: int | None, *, enabled: bool = True, width: int = 28) -> None:
        self.total = total
        self.enabled = enabled
        self.width = width
        self.started_at = time.monotonic()
        self.last_render_at = 0.0
        self.last_rendered_current: int | None = None

    def update(self, current: int) -> None:
        if not self.enabled:
            return

        now = time.monotonic()
        if current != self.total and now - self.last_render_at < 0.5:
            return

        self.last_render_at = now
        self.last_rendered_current = current
        elapsed = now - self.started_at
        rate = current / elapsed if elapsed > 0 else 0.0

        if self.total:
            fraction = min(1.0, current / self.total)
            filled = int(round(self.width * fraction))
            bar = "#" * filled + "-" * (self.width - filled)
            eta = (self.total - current) / rate if rate > 0 else None
            message = (
                f"\r[{bar}] {fraction * 100:6.2f}% "
                f"{current}/{self.total} frames "
                f"elapsed={_format_duration(elapsed)} "
                f"eta={_format_duration(eta)}"
            )
        else:
            message = (
                f"\rprocessed={current} frames "
                f"elapsed={_format_duration(elapsed)} "
                f"rate={rate:.2f} fps"
            )

        sys.stderr.write(message)
        sys.stderr.flush()

    def finish(self, current: int) -> None:
        if not self.enabled:
            return
        if self.last_rendered_current != current:
            self.update(current)
        sys.stderr.write("\n")
        sys.stderr.flush()


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"

    seconds = max(0, int(round(seconds)))
    minutes, second = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minute:02d}:{second:02d}"
    return f"{minute:02d}:{second:02d}"


if __name__ == "__main__":
    raise SystemExit(main())
