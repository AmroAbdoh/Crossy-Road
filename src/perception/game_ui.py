"""Recognize classic Android gameplay/replay controls without another model.

Only a large gold button containing a single right-pointing white triangle is
a replay target. Price text, coins, advertisements, and unknown menus are not
click targets. Unknown interfaces require manual intervention.
"""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class GameUI:
    playing: bool = False
    restart_point: tuple | None = None

    @property
    def game_over(self):
        return self.restart_point is not None


def find_restart_button(frame):
    h, w = frame.shape[:2]
    if w < h or min(h, w) < 100:
        return None
    b, g, r = cv2.split(frame)
    gold = ((r > 220) & (g > 130) & (g < 225) & (b < 125)).astype(np.uint8)*255
    gold[:int(h*0.65)] = 0
    contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (0.12*w < bw < 0.40*w and 0.06*h < bh < 0.25*h
                and 1.3 < bw/bh < 4.5 and 0.30 < (x+bw/2)/w < 0.70):
            continue
        roi = frame[y:y+bh, x:x+bw]
        white = (np.min(roi, axis=2) > 235).astype(np.uint8)*255
        shapes, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for shape in shapes:
            area = cv2.contourArea(shape)
            if not 0.04*bw*bh < area < 0.35*bw*bh:
                continue
            polygon = cv2.approxPolyDP(shape, 0.045*cv2.arcLength(shape, True), True).reshape(-1, 2)
            if len(polygon) != 3:
                continue
            sx, sy, sw, sh = cv2.boundingRect(shape)
            if not (0.60 < sw/sh < 1.60 and 0.30 < (sx+sw/2)/bw < 0.70
                    and 0.20 < (sy+sh/2)/bh < 0.80):
                continue
            tip_index = int(np.argmax(polygon[:, 0]))
            tip = polygon[tip_index]
            base = np.delete(polygon, tip_index, axis=0)
            if (abs(int(base[0, 0])-int(base[1, 0])) < sw*0.25
                    and tip[0]-max(base[:, 0]) > sw*0.60
                    and abs(tip[1]-float(base[:, 1].mean())) < sh*0.25):
                candidates.append((area, ((x+sx+sw/2)/w, (y+sy+sh/2)/h)))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def has_pause_button(frame):
    h, w = frame.shape[:2]
    if w < h or min(h, w) < 100:
        return False
    x0 = int(w*0.85)
    roi = frame[:int(h*0.30), x0:]
    b, g, r = cv2.split(roi)
    cyan = ((b > 180) & (g > 130) & (r < 160)).astype(np.uint8)*255
    # Find the white bars first. The button's cyan fill can connect to blue
    # river pixels, so its connected-component bounds are not a reliable box.
    white = (np.min(roi, axis=2) > 235).astype(np.uint8)*255
    components, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars = []
    for component in components:
        x, y, bw, bh = cv2.boundingRect(component)
        if (0.005*w < bw < 0.025*w and 0.022*h < bh < 0.085*h
                and 1.45 < bh/bw < 5 and cv2.contourArea(component) > 0.65*bw*bh
                and 0.89*w < x0+x+bw/2 < 0.98*w and 0.07*h < y+bh/2 < 0.27*h):
            bars.append((x, y, bw, bh))
    for index, first in enumerate(bars):
        for second in bars[index+1:]:
            left, right = sorted((first, second), key=lambda box: box[0])
            lx, ly, lw, lh = left
            rx, ry, rw, rh = right
            average_width, average_height = (lw+rw)/2, (lh+rh)/2
            gap = (rx+rw/2)-(lx+lw/2)
            if not (0.75 < lw/rw < 1.34 and 0.8 < lh/rh < 1.25
                    and abs((ly+lh/2)-(ry+rh/2)) < 0.15*average_height
                    and 0.9*average_width < gap < 2.8*average_width):
                continue
            gx1, gx2 = lx+lw, rx
            gy1, gy2 = max(ly, ry), min(ly+lh, ry+rh)
            if gx2 <= gx1 or gy2 <= gy1:
                continue
            # Require cyan between and around both bars, not just two white
            # letters/numbers near the top-right corner of an unrelated menu.
            between = cyan[gy1:gy2, gx1:gx2]
            margin_x, margin_y = round(average_width), round(average_height*0.65)
            around = cyan[max(0,min(ly,ry)-margin_y):min(roi.shape[0],max(ly+lh,ry+rh)+margin_y),
                          max(0,lx-margin_x):min(roi.shape[1],rx+rw+margin_x)]
            if np.mean(between > 0) > 0.75 and np.mean(around > 0) > 0.30:
                return True
    return False


def inspect_game_ui(frame):
    restart = find_restart_button(frame)
    return GameUI(playing=restart is None and has_pause_button(frame), restart_point=restart)
