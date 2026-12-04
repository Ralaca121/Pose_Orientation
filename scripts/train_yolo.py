from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "merged_dataset" / "data.yaml"
RUNS_DIR = ROOT / "runs" / "detect"

def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Data config not found: {DATA_YAML}")

    model = YOLO("yolo11n.pt")
    model.train(
        data=str(DATA_YAML),
        imgsz=640,
        epochs=100,
        patience=20,
        batch=8,
        device="mps",
        workers=0,
        project=str(RUNS_DIR),
        name="yolov11n_training",
        seed=42,
        plots=True,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.1,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
        close_mosaic=10,
    )

    best_weights = RUNS_DIR / "yolov11n_training" / "weights" / "best.pt"
    print(f"Best weights: {best_weights}")


if __name__ == "__main__":
    main()