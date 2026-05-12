"""Run vehicle detector inference from the command line."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from vehicle_detector import DEFAULT_CONFIG_PATH, VehicleDetector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Image, directory, video, or stream accepted by Ultralytics.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    detector = VehicleDetector.from_config(
        args.config,
        weights=args.weights,
        device=args.device,
        warmup=not args.no_warmup,
    )
    predict_kwargs = {"conf": args.conf} if args.conf is not None else {}
    results = detector.predict(args.source, **predict_kwargs)
    print(json.dumps([asdict(result) for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

