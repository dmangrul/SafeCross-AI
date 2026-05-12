"""Train the SafeCross vehicle detector."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import DEFAULT_CONFIG_PATH, VehicleDetectorConfig


def train(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Any:
    config = VehicleDetectorConfig.from_yaml(config_path)
    if config.training is None:
        raise ValueError(f"{config_path} does not define a training section.")

    model = YOLO(config.training_model_ref, task=config.task)
    return model.train(**config.training.to_ultralytics_args())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the vehicle detector YAML config.",
    )
    args = parser.parse_args(argv)

    train(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

