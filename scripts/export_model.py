from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs" / "detect" / "yolov11n_training" / "weights" / "best.pt"

def main():
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Model weights not found at {WEIGHTS}")

    model = YOLO(str(WEIGHTS))
    exported_path = model.export(format="onnx", imgsz=640, device="cpu", simplify=False)
    print(f"Exported model: {exported_path}")

if __name__ == "__main__":
    main()