"""Background optical flow used to separate hops from camera scrolling."""
import cv2
import numpy as np
from src.perception.state_extractor import CAR, LOG, PLAYER


class CameraMotion:
    def __init__(self, minimum_tracks=12, max_gap=1.5):
        self.minimum_tracks, self.max_gap = minimum_tracks, max_gap
        self.reset()

    def reset(self):
        self.previous_gray = self.previous_mask = self.previous_timestamp = None

    def estimate(self, frame, detections, timestamp):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        factor = min(1.0, 640 / gray.shape[1])
        gray = cv2.resize(gray, None, fx=factor, fy=factor)
        h, w = gray.shape
        mask = np.full_like(gray, 255)
        mask[:int(h * 0.18)] = 0
        mask[int(h * 0.94):] = 0
        for item in detections:
            if item["class"] not in (CAR, LOG, PLAYER):
                continue
            x1, y1, x2, y2 = np.asarray(item["bbox"]) * factor
            cv2.rectangle(mask, (max(0, int(x1)-8), max(0, int(y1)-8)),
                          (min(w-1, int(x2)+8), min(h-1, int(y2)+8)), 0, -1)
        shift, reliable = np.zeros(2), False
        if (self.previous_gray is not None and self.previous_gray.shape == gray.shape
                and 0 < timestamp - self.previous_timestamp <= self.max_gap):
            points = cv2.goodFeaturesToTrack(self.previous_gray, maxCorners=250,
                                           qualityLevel=0.02, minDistance=8, mask=self.previous_mask)
            if points is not None and len(points) >= self.minimum_tracks:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous_gray, gray, points, None)
                if moved is not None:
                    back, reverse_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous_gray, moved, None)
                    if back is not None:
                        a, b = points.reshape(-1, 2), moved.reshape(-1, 2)
                        good = status.ravel().astype(bool) & reverse_status.ravel().astype(bool)
                        good &= np.linalg.norm(a-back.reshape(-1, 2), axis=1) < 1.5
                        good &= np.isfinite(b).all(axis=1)
                        indexes = np.rint(np.nan_to_num(b)).astype(int)
                        inside = (indexes[:, 0] >= 0) & (indexes[:, 0] < w) & (indexes[:, 1] >= 0) & (indexes[:, 1] < h)
                        good &= inside
                        clipped = np.clip(indexes, (0, 0), (w-1, h-1))
                        good &= mask[clipped[:, 1], clipped[:, 0]] > 0
                        if good.sum() >= self.minimum_tracks:
                            deltas = b[good] - a[good]
                            median = np.median(deltas, axis=0)
                            inliers = np.linalg.norm(deltas-median, axis=1) < 2.0
                            locations = a[good][inliers]
                            if (inliers.sum() >= self.minimum_tracks and inliers.mean() >= 0.65
                                    and np.ptp(locations[:, 0]) > w * 0.25
                                    and np.ptp(locations[:, 1]) > h * 0.20
                                    and np.linalg.norm(median) < max(h, w) * 0.15):
                                shift, reliable = np.median(deltas[inliers], axis=0) / factor, True
        self.previous_gray, self.previous_mask, self.previous_timestamp = gray, mask, timestamp
        return shift, reliable
