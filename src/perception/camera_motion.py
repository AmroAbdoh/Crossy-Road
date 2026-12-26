"""Measure how much the camera moved between two frames.

We follow small background points from one frame to the next. Without this,
camera scrolling would look like the player or the cars moving.
"""
import cv2
import numpy as np
from src.settings import CAR, LOG, MAX_GAP, PLAYER

MIN_POINTS = 12


class CameraMotion:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None                             # (gray frame, background mask, time)

    def estimate(self, frame, detections, now):
        """Return (shift in pixels, True if we could measure it)."""
        scale = min(1.0, 640 / frame.shape[1])           # a smaller image is faster
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
        mask = self.background_mask(gray, detections, scale)
        previous, self.previous = self.previous, (gray, mask, now)
        if (previous is None or previous[0].shape != gray.shape
                or not 0 < now - previous[2] <= MAX_GAP):
            return np.zeros(2), False
        shift = self.track(previous[0], previous[1], gray, mask)
        return (np.zeros(2), False) if shift is None else (shift / scale, True)

    def background_mask(self, gray, detections, scale):
        """White = background. Moving objects and the score area are black."""
        height, width = gray.shape
        mask = np.full_like(gray, 255)
        mask[:int(height * 0.18)] = 0
        mask[int(height * 0.94):] = 0
        for d in detections:
            if d["class"] in (CAR, LOG, PLAYER):
                x1, y1, x2, y2 = (int(value * scale) for value in d["bbox"])
                cv2.rectangle(mask, (max(0, x1 - 8), max(0, y1 - 8)),
                              (min(width - 1, x2 + 8), min(height - 1, y2 + 8)), 0, -1)
        return mask

    def track(self, old_gray, old_mask, gray, mask):
        height, width = gray.shape
        points = cv2.goodFeaturesToTrack(old_gray, maxCorners=250, qualityLevel=0.02,
                                         minDistance=8, mask=old_mask)
        if points is None or len(points) < MIN_POINTS:
            return None
        moved, found, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, points, None)
        back, found_back, _ = cv2.calcOpticalFlowPyrLK(gray, old_gray, moved, None)
        start, end, back = (p.reshape(-1, 2) for p in (points, moved, back))

        # Keep points that return to where they started and are still on the background.
        good = (found.ravel() == 1) & (found_back.ravel() == 1) & np.isfinite(end).all(axis=1)
        good &= np.linalg.norm(start - back, axis=1) < 1.5
        x, y = np.rint(np.nan_to_num(end)).astype(int).T
        good &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
        good &= mask[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)] > 0
        if good.sum() < MIN_POINTS:
            return None

        # Most points must agree on one movement, and be spread over the screen.
        start, shifts = start[good], end[good] - start[good]
        median = np.median(shifts, axis=0)
        agree = np.linalg.norm(shifts - median, axis=1) < 2.0
        spread = np.ptp(start[agree], axis=0) if agree.any() else np.zeros(2)
        if (agree.sum() < MIN_POINTS or agree.mean() < 0.65
                or spread[0] <= width * 0.25 or spread[1] <= height * 0.20
                or np.linalg.norm(median) >= max(height, width) * 0.15):
            return None
        return np.median(shifts[agree], axis=0)
