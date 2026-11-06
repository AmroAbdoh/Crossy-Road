"""Check the unchanged YOLO model on existing labels, without training or recaching."""
import argparse
import json
import cv2
import numpy as np
from src.config import load_config, project_path

NAMES = ("car", "log", "player", "train_light_on", "lily_pad")


def intersection_over_union(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lower, upper = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    intersection = np.maximum(0, upper-lower).prod()
    union = np.maximum(0, a[2:]-a[:2]).prod()+np.maximum(0, b[2:]-b[:2]).prod()-intersection
    return float(intersection/union) if union > 0 else 0.0


def evaluate(config, split="val", detector=None):
    from src.perception.detector import Detector
    detector = detector if detector is not None else Detector(config=config.perception)
    directory = project_path(f"dataset/images/{split}")
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if not images:
        raise ValueError(f"No existing images in {directory}")
    counts = {cls: {"ground_truth": 0, "predictions": 0, "matched": 0} for cls in range(5)}
    player_images_matched = 0
    for path in images:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Invalid image: {path}")
        h, w = image.shape[:2]
        label_path = project_path(f"dataset/labels/{split}/{path.stem}.txt")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing existing label: {label_path}")
        truth = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            values = list(map(float, line.split()))
            if len(values) != 5 or not np.isfinite(values).all() or values[0] not in range(5):
                raise ValueError(f"Invalid label in {label_path}: {line}")
            cls, x, y, width, height = values
            truth.append({"class": int(cls), "bbox": ((x-width/2)*w, (y-height/2)*h, (x+width/2)*w, (y+height/2)*h)})
            counts[int(cls)]["ground_truth"] += 1
        predicted = [d for d in detector.detect(image)
                     if d["conf"] >= (config.perception.player_confidence if d["class"] == 2 else config.perception.confidence)]
        used, player_match = set(), False
        for detection in sorted(predicted, key=lambda d: -d["conf"]):
            cls = detection["class"]
            counts[cls]["predictions"] += 1
            candidates = [(intersection_over_union(detection["bbox"], item["bbox"]), index)
                          for index, item in enumerate(truth) if index not in used and item["class"] == cls]
            if candidates:
                overlap, index = max(candidates)
                if overlap >= 0.5:
                    used.add(index)
                    counts[cls]["matched"] += 1
                    player_match |= cls == 2
        player_images_matched += player_match
    for values in counts.values():
        values["precision"] = values["matched"]/values["predictions"] if values["predictions"] else None
        values["recall"] = values["matched"]/values["ground_truth"] if values["ground_truth"] else None
    return {"split": split, "images": len(images), "iou_threshold": 0.5,
            "object_confidence": config.perception.confidence, "player_confidence": config.perception.player_confidence,
            "car_confidence": config.perception.car_confidence, "log_confidence": config.perception.log_confidence,
            "player_images_matched": player_images_matched,
            "classes": {NAMES[cls]: values for cls, values in counts.items()},
            "note": "Fixed-threshold precision/recall on existing images, not mAP or a gameplay benchmark. No data or model weights were changed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--output", help="Optional JSON report")
    args = parser.parse_args()
    report = evaluate(load_config(args.config), args.split)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        path = project_path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text+"\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
