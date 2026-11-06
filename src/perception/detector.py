"""Use the existing YOLO weights and validate their class mapping."""
from src.config import PerceptionConfig, project_path
from src.perception.state_extractor import clean_detections


class Detector:
    def __init__(self, model_path=None, config=None):
        self.config = config or PerceptionConfig()
        path = project_path(model_path or self.config.model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {path}")
        # Keep heavyweight inference and settings initialization out of imports.
        from ultralytics import YOLO
        self.model = YOLO(str(path))
        expected = {0: "car", 1: "log", 2: "player", 3: "train_light_on", 4: "lily_pad"}
        actual = {int(k): str(v).lower() for k, v in self.model.names.items()}
        if actual != expected:
            raise ValueError(f"YOLO class mapping differs from the project dataset: {actual}")

    def detect(self, frame):
        results = self.model.predict(frame, imgsz=self.config.image_size,
                                     conf=self.config.confidence, device=self.config.device,
                                     verbose=False)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for row in result.boxes.data.detach().cpu().tolist():
                x1, y1, x2, y2, confidence, cls = row[:6]
                detections.append({"class": int(cls), "conf": confidence,
                                   "bbox": (x1, y1, x2, y2)})
        thresholds = {0: self.config.car_confidence, 1: self.config.log_confidence}
        # Keep weaker player candidates for nearby temporal recovery; initial
        # acquisition still requires the stricter player_confidence threshold.
        return [d for d in clean_detections(detections, frame.shape)
                if d["conf"] >= thresholds.get(d["class"], self.config.confidence)]
