"""Order-independent relative objects, temporal velocity, and player tracking."""
from dataclasses import dataclass
import numpy as np
from src.config import PerceptionConfig

CAR, LOG, PLAYER, TRAIN_LIGHT, LILY = range(5)
OBJECT_CLASSES = (CAR, LOG, LILY, TRAIN_LIGHT)
OBJECT_FEATURES = ("present", "dx", "dy", "width", "height", "vx", "vy", "velocity_known", "confidence")
BASE_FEATURES = ("player_visible", "player_confidence", "player_x", "player_y", "player_width", "player_height", "on_log", "on_lily", "camera_motion_known", "time_without_progress", "recent_rail_warning")


def feature_names(config=None):
    config = config or PerceptionConfig()
    objects = [f"class_{cls}_{slot}_{name}" for cls in OBJECT_CLASSES
               for slot in range(config.nearest_objects) for name in OBJECT_FEATURES]
    return BASE_FEATURES + tuple(objects) + tuple(f"blocked_{a}" for a in range(4))


def clean_detections(detections, frame_shape):
    """Reject malformed/nonfinite boxes before they can poison replay."""
    h, w = frame_shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("Frame dimensions must be positive")
    cleaned = []
    for item in detections:
        try:
            cls = int(item["class"])
            confidence = float(item.get("conf", 1.0))
            box = np.asarray(item["bbox"], dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or not np.isfinite(confidence):
                continue
            if not 0 <= confidence <= 1 or cls not in range(5):
                continue
            box[[0, 2]] = np.clip(box[[0, 2]], 0, w)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, h)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            cleaned.append({"class": cls, "conf": confidence, "bbox": tuple(box.tolist())})
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    return sorted(cleaned, key=lambda d: (d["class"], -d["conf"], *d["bbox"]))


def center(box):
    return np.array(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), dtype=float)


def foot(box, fraction=0.9):
    return np.array(((box[0] + box[2]) / 2, box[1] + fraction * (box[3] - box[1])), dtype=float)


@dataclass
class Observation:
    state: np.ndarray
    player: dict | None
    detections: list
    objects: list
    timestamp: float
    camera_shift: np.ndarray
    camera_known: bool
    on_log: bool
    on_lily: bool


class StateExtractor:
    def __init__(self, config=None):
        self.config = config or PerceptionConfig()
        self.names = feature_names(self.config)
        self.reset()

    @property
    def state_size(self):
        return len(self.names)

    def reset(self):
        self.previous = None
        self.previous_shape = None
        self.last_warning_time = None

    def _player(self, detections, scale, timestamp):
        candidates = [d for d in detections if d["class"] == PLAYER and d["conf"] >= self.config.player_confidence]
        previous = self.previous
        if previous and previous.player and timestamp - previous.timestamp <= self.config.max_tracking_gap:
            anchor = center(previous.player["bbox"]) / scale
            candidates += [d for d in detections if d["class"] == PLAYER
                           and self.config.confidence <= d["conf"] < self.config.player_confidence
                           and np.linalg.norm(center(d["bbox"]) / scale - anchor) < 0.08]
            return max(candidates, key=lambda d: d["conf"] - min(0.5, np.linalg.norm(center(d["bbox"]) / scale - anchor)), default=None)
        return max(candidates, key=lambda d: d["conf"], default=None)

    def observe(self, detections, frame_shape, timestamp, camera_shift=None,
                camera_known=False, blocked=None, idle_fraction=0.0):
        h, w = frame_shape[:2]
        if not np.isfinite(timestamp):
            raise ValueError("Observation timestamp must be finite")
        scale = np.array((w, h), dtype=float)
        if self.previous_shape is not None and self.previous_shape != (h, w):
            self.reset()
        detections = clean_detections(detections, frame_shape)
        if any(d["class"] == TRAIN_LIGHT for d in detections):
            self.last_warning_time = timestamp
        recent_warning = (max(0.0, 1-(timestamp-self.last_warning_time)/self.config.warning_history_seconds)
                          if self.last_warning_time is not None else 0.0)
        player = self._player(detections, scale, timestamp)
        camera_shift = np.asarray(camera_shift if camera_shift is not None else (0, 0), dtype=float)
        if camera_shift.shape != (2,) or not np.isfinite(camera_shift).all():
            raise ValueError("Camera shift must contain two finite pixel offsets")
        anchor = foot(player["bbox"], self.config.player_foot_fraction) if player else scale / 2
        dt = timestamp - self.previous.timestamp if self.previous else 0
        previous_objects = list(self.previous.objects) if self.previous else []
        inverse_axes=np.linalg.inv(np.column_stack((self.config.right_vector,self.config.forward_vector)))
        used, objects = set(), []
        for detection in (d for d in detections if d["class"] in OBJECT_CLASSES):
            c = center(detection["bbox"])
            velocity, known = np.zeros(2), False
            if camera_known and 0 < dt <= self.config.max_tracking_gap:
                matches = [(np.linalg.norm((c - center(old["bbox"]) - camera_shift) / scale), i, old)
                           for i, old in enumerate(previous_objects)
                           if i not in used and old["class"] == detection["class"]]
                if matches:
                    if detection["class"] in (CAR,LOG):
                        # Cars/logs travel along their row. Matching an object
                        # in the next row invents a dangerous diagonal velocity.
                        matches=[match for match in matches
                                 if abs((inverse_axes@((c-center(match[2]["bbox"])-camera_shift)/scale))[1])<0.45]
                if matches:
                    distance, index, old = min(matches, key=lambda m: (m[0], m[1]))
                    if distance < 0.25:
                        used.add(index)
                        velocity = (c - center(old["bbox"]) - camera_shift) / scale / dt
                        known = True
            objects.append({**detection, "velocity": velocity, "velocity_known": known})

        def supported(cls):
            if player is None:
                return False
            pbox = player["bbox"]
            tolerance = (pbox[3] - pbox[1]) * 0.15
            return any(d["class"] == cls and d["conf"] >= self.config.support_confidence
                       and d["bbox"][0] <= anchor[0] <= d["bbox"][2]
                       and d["bbox"][1] - tolerance <= anchor[1] <= d["bbox"][3] + tolerance
                       for d in objects)

        on_log, on_lily = supported(LOG), supported(LILY)
        if player:
            x1, y1, x2, y2 = player["bbox"]
            base = [1, player["conf"], *(anchor / scale), (x2-x1)/w, (y2-y1)/h,
                    float(on_log), float(on_lily), float(camera_known), float(np.clip(idle_fraction, 0, 1)), recent_warning]
        else:
            base = [0, 0, 0, 0, 0, 0, 0, 0, float(camera_known), float(np.clip(idle_fraction, 0, 1)), recent_warning]
        vector = list(base)
        for cls in OBJECT_CLASSES:
            nearest = sorted((d for d in objects if d["class"] == cls),
                             key=lambda d: (np.linalg.norm((center(d["bbox"])-anchor)/scale), -d["conf"], *d["bbox"]))
            for slot in range(self.config.nearest_objects):
                if slot >= len(nearest):
                    vector.extend([0.0] * len(OBJECT_FEATURES))
                    continue
                obj = nearest[slot]
                x1, y1, x2, y2 = obj["bbox"]
                delta = np.clip((center(obj["bbox"]) - anchor) / scale, -1, 1)
                velocity = np.clip(obj["velocity"], -2, 2) / 2
                vector.extend([1, *delta, (x2-x1)/w, (y2-y1)/h,
                               *velocity, float(obj["velocity_known"]), obj["conf"]])
        vector.extend(np.clip(blocked if blocked is not None else np.zeros(4), 0, 1))
        state = np.asarray(vector, dtype=np.float32)
        if state.shape != (self.state_size,) or not np.isfinite(state).all():
            raise ValueError("Observation has invalid dimensions or nonfinite values")
        observation = Observation(state, player, detections, objects, float(timestamp),
                                  camera_shift, bool(camera_known), on_log, on_lily)
        self.previous, self.previous_shape = observation, (h, w)
        return observation


def extract_state(detections, frame_shape):
    """Stateless convenience; the live environment uses StateExtractor."""
    return StateExtractor().observe(detections, frame_shape, 0.0).state
