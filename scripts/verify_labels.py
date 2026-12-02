"""Draw YOLO labels on sample images for visual dataset verification.

Run from the repository root:
    python scripts/verify_labels.py --split train
"""

import argparse
import math
from pathlib import Path

import cv2
import yaml


DATASET_DIR = Path("data/merged_dataset")
OUTPUT_DIR = Path("runs/label_check")
EXPECTED_CLASS_NAMES = [
    "bin_aruco",
    "computer_aruco",
    "water_bottle_markerless",
    "mug_markerless",
    "phone_markerless",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_BOUNDARY_TOLERANCE = 1e-6


def load_and_check_class_names():
    """Confirm data.yaml uses the coursework's expected class-ID mapping."""
    data_yaml = DATASET_DIR / "data.yaml"
    with data_yaml.open(encoding="utf-8") as file:
        dataset_config = yaml.safe_load(file)

    names = dataset_config.get("names")
    if isinstance(names, dict):
        actual_names = [
            names.get(index, names.get(str(index)))
            for index in range(len(EXPECTED_CLASS_NAMES))
        ]
    elif isinstance(names, list):
        actual_names = names
    else:
        raise ValueError(f"{data_yaml} must define class names as a list or mapping")

    actual_names = [str(name) for name in actual_names]
    if actual_names != EXPECTED_CLASS_NAMES:
        raise ValueError(
            "Class mapping mismatch.\n"
            f"Expected: {EXPECTED_CLASS_NAMES}\n"
            f"Found:    {actual_names}"
        )

    return actual_names


def find_split_files(split):
    """Find images and matching YOLO labels in common dataset layouts."""
    candidates = [
        (DATASET_DIR / split / "images", DATASET_DIR / split / "labels"),
        (DATASET_DIR / "images" / split, DATASET_DIR / "labels" / split),
        (DATASET_DIR / split, DATASET_DIR / split),
    ]

    for image_dir, label_dir in candidates:
        if not image_dir.is_dir() or not label_dir.is_dir():
            continue

        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            return images, label_dir

    raise FileNotFoundError(
        f"Could not find images and labels for split '{split}' under {DATASET_DIR}"
    )


def draw_labels(image, label_path, class_names):
    """Read normalized YOLO boxes, validate them, and draw them on an image."""
    height, width = image.shape[:2]

    with label_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            values = line.split()
            if not values:
                continue
            if len(values) != 5:
                raise ValueError(
                    f"{label_path}:{line_number}: expected 5 values, got {len(values)}"
                )

            try:
                class_id = int(values[0])
                center_x, center_y, box_width, box_height = map(float, values[1:])
            except ValueError as error:
                raise ValueError(
                    f"{label_path}:{line_number}: invalid YOLO label values"
                ) from error

            coordinates = (center_x, center_y, box_width, box_height)
            if not all(math.isfinite(value) for value in coordinates):
                raise ValueError(f"{label_path}:{line_number}: non-finite box value")
            if not 0 <= class_id < len(class_names):
                raise ValueError(f"{label_path}:{line_number}: class ID {class_id} is invalid")
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"{label_path}:{line_number}: box width and height must be positive")

            left = center_x - box_width / 2
            top = center_y - box_height / 2
            right = center_x + box_width / 2
            bottom = center_y + box_height / 2
            if not (
                -BOX_BOUNDARY_TOLERANCE <= left <= right <= 1 + BOX_BOUNDARY_TOLERANCE
                and -BOX_BOUNDARY_TOLERANCE <= top <= bottom <= 1 + BOX_BOUNDARY_TOLERANCE
            ):
                raise ValueError(
                    f"{label_path}:{line_number}: box extends outside image boundaries"
                )

            x1 = max(0, min(width - 1, round(left * width)))
            y1 = max(0, min(height - 1, round(top * height)))
            x2 = max(0, min(width - 1, round(right * width)))
            y2 = max(0, min(height - 1, round(bottom * height)))

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                class_names[class_id],
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--max-images", type=int, default=20)
    args = parser.parse_args()

    if args.max_images <= 0:
        parser.error("--max-images must be greater than zero")

    class_names = load_and_check_class_names()
    images, label_dir = find_split_files(args.split)
    preview_dir = OUTPUT_DIR / args.split
    preview_dir.mkdir(parents=True, exist_ok=True)

    checked = 0
    for image_path in images[:args.max_images]:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")

        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label file for {image_path}: {label_path}")

        preview = draw_labels(image, label_path, class_names)
        preview_path = preview_dir / f"{image_path.stem}_preview.jpg"
        if not cv2.imwrite(str(preview_path), preview):
            raise OSError(f"Could not save preview: {preview_path}")
        checked += 1

    print(f"Checked {checked} {args.split} images.")
    print(f"Review the annotated previews in: {preview_dir}")


if __name__ == "__main__":
    main()