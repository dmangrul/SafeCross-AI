"""Export MIO-TCD localization data to Ultralytics YOLO format."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml
from PIL import Image

from .labels import VEHICLE_CLASSES


def export_mio_tcd_yolo(
    raw_root: str | Path = "MIO-TCD-Localization-Data",
    output_root: str | Path = "data/processed/mio_tcd_yolo",
    val_fraction: float = 0.1,
    seed: int = 42,
    classes: tuple[str, ...] = VEHICLE_CLASSES,
    symlink_images: bool = True,
) -> Path:
    """Create an Ultralytics YOLO dataset from MIO-TCD localization labels."""

    raw_root = Path(raw_root)
    output_root = Path(output_root)
    image_dir = raw_root / "train"
    annotation_file = raw_root / "gt_train.csv"

    if not image_dir.exists():
        raise FileNotFoundError(f"MIO-TCD train image directory not found: {image_dir}")
    if not annotation_file.exists():
        raise FileNotFoundError(f"MIO-TCD ground truth CSV not found: {annotation_file}")

    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    annotations = _read_annotations(annotation_file, class_to_idx)
    image_paths = sorted(image_dir.glob("*.jpg"))
    train_paths, val_paths = _split_paths(image_paths, val_fraction=val_fraction, seed=seed)

    for split, paths in (("train", train_paths), ("val", val_paths)):
        _export_split(
            split=split,
            image_paths=paths,
            annotations=annotations,
            output_root=output_root,
            symlink_images=symlink_images,
        )

    data_yaml_path = output_root / "data.yaml"
    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    with data_yaml_path.open("w") as data_yaml_file:
        yaml.safe_dump(data_yaml, data_yaml_file, sort_keys=False)

    print(f"Exported {len(train_paths)} train images and {len(val_paths)} val images.")
    print(f"Wrote {data_yaml_path}")
    return data_yaml_path


def _read_annotations(annotation_file: Path, class_to_idx: dict[str, int]) -> dict[str, list[str]]:
    annotations: dict[str, list[str]] = {}

    with annotation_file.open() as csv_file:
        for line_number, line in enumerate(csv_file, start=1):
            fields = line.strip().split(",")
            if len(fields) != 6:
                raise ValueError(f"Expected 6 columns in {annotation_file}:{line_number}")

            image_id, class_name, xmin, ymin, xmax, ymax = fields
            if class_name not in class_to_idx:
                continue

            annotations.setdefault(image_id, []).append(
                ",".join([str(class_to_idx[class_name]), xmin, ymin, xmax, ymax])
            )

    return annotations


def _split_paths(
    image_paths: list[Path],
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    shuffled = list(image_paths)
    random.Random(seed).shuffle(shuffled)
    val_count = int(round(len(shuffled) * val_fraction))
    val_paths = sorted(shuffled[:val_count])
    train_paths = sorted(shuffled[val_count:])
    return train_paths, val_paths


def _export_split(
    split: str,
    image_paths: list[Path],
    annotations: dict[str, list[str]],
    output_root: Path,
    symlink_images: bool,
) -> None:
    output_image_dir = output_root / "images" / split
    output_label_dir = output_root / "labels" / split
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(image_paths, start=1):
        image_id = image_path.stem
        output_image_path = output_image_dir / image_path.name
        output_label_path = output_label_dir / f"{image_id}.txt"

        _link_or_copy_image(image_path, output_image_path, symlink_images=symlink_images)
        _write_yolo_label_file(
            image_path=image_path,
            raw_annotations=annotations.get(image_id, []),
            output_label_path=output_label_path,
        )

        if index % 5000 == 0:
            print(f"{split}: exported {index}/{len(image_paths)} images")


def _link_or_copy_image(source: Path, destination: Path, symlink_images: bool) -> None:
    if destination.exists() or destination.is_symlink():
        return

    if symlink_images:
        destination.symlink_to(source.resolve())
        return

    destination.write_bytes(source.read_bytes())


def _write_yolo_label_file(
    image_path: Path,
    raw_annotations: list[str],
    output_label_path: Path,
) -> None:
    with Image.open(image_path) as image:
        width, height = image.size

    yolo_rows = []
    for row in raw_annotations:
        class_id, xmin, ymin, xmax, ymax = row.split(",")
        xmin_f = max(0.0, min(float(width), float(xmin)))
        ymin_f = max(0.0, min(float(height), float(ymin)))
        xmax_f = max(0.0, min(float(width), float(xmax)))
        ymax_f = max(0.0, min(float(height), float(ymax)))

        box_width = xmax_f - xmin_f
        box_height = ymax_f - ymin_f
        if box_width <= 0 or box_height <= 0:
            continue

        x_center = xmin_f + box_width / 2.0
        y_center = ymin_f + box_height / 2.0
        yolo_rows.append(
            f"{class_id} "
            f"{x_center / width:.8f} "
            f"{y_center / height:.8f} "
            f"{box_width / width:.8f} "
            f"{box_height / height:.8f}"
        )

    output_label_path.write_text("\n".join(yolo_rows) + ("\n" if yolo_rows else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default="MIO-TCD-Localization-Data")
    parser.add_argument("--output-root", default="data/processed/mio_tcd_yolo")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images instead of symlinking them.",
    )
    args = parser.parse_args(argv)

    export_mio_tcd_yolo(
        raw_root=args.raw_root,
        output_root=args.output_root,
        val_fraction=args.val_fraction,
        seed=args.seed,
        symlink_images=not args.copy_images,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

