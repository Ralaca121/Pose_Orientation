import argparse
from pathlib import Path
from time import perf_counter

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "runs" / "detect" / "yolov11n_training" / "weights"
MODELS = {
    "PyTorch": WEIGHTS_DIR / "best.pt",
    "ONNX": WEIGHTS_DIR / "best.onnx",
    "NCNN": WEIGHTS_DIR / "best_ncnn_model",
}

def benchmark(model_path, image, imgsz, warmup, iterations):
    """Retirn the average millisecond per prediction per model."""
    model = YOLO(str(model_path), task="detect")
    for _ in range(warmup):# Warm_up runs are excluded
        model.predict(image, imgsz=imgsz, device="cpu", verbose=False)
    
    start = perf_counter()
    for _ in range(iterations):
        model.predict(image, imgsz=imgsz, device="cpu", verbose=False)
    elapsed = perf_counter() - start
    return elapsed / iterations * 1000

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Image used for every prediction")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    if not args.image.is_file():
        raise FileNotFoundError(f"Image not found: {args.image}")

    print(f"{'Format':<10} {'ms/image':<10}{'images':<12}")
    for name,path in MODELS.items():
        if not path.exists():
            print(f"{name:<10}{'missing':>10}")
            continue
        ms = benchmark(path, args.image, args.imgsz, args.warmup, args.iterations)
        print(f"{name:<10} {ms:<10.1f} {1000 / ms:<12.2f}")

if __name__ == "__main__":
    main()