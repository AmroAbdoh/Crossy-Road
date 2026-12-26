"""Find the objects in a frame with YOLO."""
from ultralytics import YOLO
from src.settings import CLASS_NAMES, MIN_CONFIDENCE, YOLO_MODEL


class Detector:
    def __init__(self):
        self.model = YOLO(str(YOLO_MODEL))
        if tuple(self.model.names.values()) != CLASS_NAMES:
            raise ValueError(f"This YOLO model has different classes: {self.model.names}")

    def detect(self, frame):
        result = self.model.predict(frame, imgsz=640, conf=min(MIN_CONFIDENCE.values()),
                                    device="cpu", verbose=False)[0]
        detections = []
        for x1, y1, x2, y2, conf, cls in result.boxes.data.tolist():
            if conf >= MIN_CONFIDENCE[int(cls)] and x2 > x1 and y2 > y1:
                detections.append({"class": int(cls), "conf": conf, "bbox": (x1, y1, x2, y2)})
        return sorted(detections, key=lambda d: (d["class"], -d["conf"], d["bbox"]))
