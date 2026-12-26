"""Use colours to tell if a place on the screen is water, grass or road."""
import cv2
import numpy as np
from src.settings import RIGHT_HOP


class Terrain:
    def __init__(self, frame, detections):
        self.height, self.width = frame.shape[:2]
        self.hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.free = np.ones((self.height, self.width), dtype=bool)   # pixels with no object
        for d in detections:
            x1, y1, x2, y2 = (max(0, int(value)) for value in d["bbox"])
            self.free[y1:y2 + 1, x1:x2 + 1] = False

    def kind(self, point):
        """Look at 7 small squares along the row of this point."""
        size = np.array([self.width, self.height])
        hop = RIGHT_HOP * size
        r = max(2, int(np.linalg.norm(hop) * 0.09))      # half the size of a square
        samples = []
        for offset in (-1.3, -0.85, -0.4, 0, 0.4, 0.85, 1.3):
            x, y = np.rint(point * size + offset * hop).astype(int)
            if not (r <= x < self.width - r and max(r, self.height * 0.22) <= y < self.height - r):
                continue
            square = slice(y - r, y + r + 1), slice(x - r, x + r + 1)
            free = self.free[square]
            if free.mean() >= 0.35:
                samples.append(self.hsv[square][free])
        if len(samples) < 2:
            return "unknown"
        hue, saturation, value = np.concatenate(samples).T
        water = (hue >= 85) & (hue <= 110) & (saturation >= 85) & (value >= 145)
        grass = (hue >= 28) & (hue <= 55) & (saturation >= 70) & (value >= 110)
        road = (saturation <= 85) & (value >= 45) & (value <= 155)
        scores = {"water": water.mean(), "grass": grass.mean(), "road": road.mean()}
        best = max(scores, key=scores.get)
        return best if scores[best] >= (0.60 if best == "road" else 0.55) else "unknown"
