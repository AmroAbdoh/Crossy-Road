"""Train the Crossy Road YOLO detector from the labeled project dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_file(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/pretrained/yolov8n.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="crossy")
    args = parser.parse_args()

    weights = project_file(args.weights)
    data = project_file(args.data)
    if not weights.is_file():
        parser.error(f"Model weights not found: {weights}")
    if not data.is_file():
        parser.error(f"Dataset configuration not found: {data}")

    model = YOLO(str(weights))
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch,
        project=str(PROJECT_ROOT / "experiments" / "yolo" / "runs" / "detect"),
        name=args.name,
    )


if __name__ == "__main__":
    main()
