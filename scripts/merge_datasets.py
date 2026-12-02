import random
import shutil
import yaml
from pathlib import Path

random.seed(42)

# --- CONFIGURATION ---
DATASET_1_DIR = Path("raw_datasets/dataset_1")
DATASET_2_DIR = Path("raw_datasets/dataset_2")
OUTPUT_DIR = Path("data/merged_dataset")

# Map old class IDs -> unified 0..4 IDs
DS1_CLASS_MAP = {
    0: 0,  # Bin -> bin_aruco
    3: 1,  # Computer -> computer_aruco
}

DS2_CLASS_MAP = {
    7: 2,  # water_bottle -> water_bottle_markerless
    2: 3,  # mug -> mug_markerless
    5: 4,  # phone -> phone_markerless
}

UNIFIED_NAMES = {
    0: "bin_aruco",
    1: "computer_aruco",
    2: "water_bottle_markerless",
    3: "mug_markerless",
    4: "phone_markerless",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_BG_RATIO = 0.15  # Keep up to 15% negative/background frames per split


def get_split_dirs(src_root: Path, layout: str, split: str):
    """Return (img_dir, lbl_dir) supporting both split-first and type-first layouts."""
    if layout == "split_first":
        candidates = ["valid", "val"] if split == "val" else [split]
        for folder in candidates:
            img_dir = src_root / folder / "images"
            lbl_dir = src_root / folder / "labels"
            if img_dir.exists():
                return img_dir, lbl_dir
    elif layout == "type_first":
        candidates = ["val", "valid"] if split == "val" else [split]
        for folder in candidates:
            img_dir = src_root / "images" / folder
            lbl_dir = src_root / "labels" / folder
            if img_dir.exists():
                return img_dir, lbl_dir
    return None, None


def process_dataset(src_root: Path, layout: str, prefix: str, class_map: dict, out_root: Path):
    stats = {k: 0 for k in UNIFIED_NAMES}
    bg_saved = 0

    for split in ["train", "val", "test"]:
        img_dir, lbl_dir = get_split_dirs(src_root, layout, split)
        if img_dir is None or not img_dir.exists():
            print(f"[INFO] Skipping missing split '{split}' in {src_root}")
            continue

        out_img_dir = out_root / split / "images"
        out_lbl_dir = out_root / split / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        positives = []
        negatives = []

        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            remapped_lines = []

            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                with open(lbl_path, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        old_id = int(parts[0])
                        if old_id in class_map:
                            new_id = class_map[old_id]
                            remapped_lines.append(f"{new_id} {' '.join(parts[1:])}\n")

            if remapped_lines:
                positives.append((img_path, remapped_lines))
            else:
                negatives.append(img_path)

        # Copy all positive images & remapped labels
        for img_path, lines in positives:
            new_stem = f"{prefix}_{img_path.stem}"
            shutil.copy2(img_path, out_img_dir / f"{new_stem}{img_path.suffix.lower()}")
            with open(out_lbl_dir / f"{new_stem}.txt", "w") as f:
                f.writelines(lines)
            for line in lines:
                cid = int(line.split()[0])
                stats[cid] += 1

        # Sample up to MAX_BG_RATIO negative/background images
        max_neg = int(len(positives) * MAX_BG_RATIO)
        sampled_neg = random.sample(negatives, min(len(negatives), max_neg))
        for img_path in sampled_neg:
            new_stem = f"{prefix}_{img_path.stem}"
            shutil.copy2(img_path, out_img_dir / f"{new_stem}{img_path.suffix.lower()}")
            (out_lbl_dir / f"{new_stem}.txt").touch()
            bg_saved += 1

    return stats, bg_saved


if __name__ == "__main__":
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    s1, bg1 = process_dataset(DATASET_1_DIR, "split_first", "ds1", DS1_CLASS_MAP, OUTPUT_DIR)
    s2, bg2 = process_dataset(DATASET_2_DIR, "type_first", "ds2", DS2_CLASS_MAP, OUTPUT_DIR)

    data_yaml = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": UNIFIED_NAMES,
    }

    with open(OUTPUT_DIR / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print("\n=== Dataset Merge Complete ===")
    for cid, name in UNIFIED_NAMES.items():
        print(f"Class {cid} ({name}): {s1[cid] + s2[cid]} bounding boxes")
    print(f"Background/negative images kept: {bg1 + bg2}")
    print(f"Unified config written to: {OUTPUT_DIR / 'data.yaml'}")
