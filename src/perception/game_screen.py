"""Find out if we are playing or if the game is over, by looking for two buttons."""
import cv2
import numpy as np


def white_shapes(image):
    white = (image.min(axis=2) > 235).astype(np.uint8) * 255
    return cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def is_play_triangle(shape, button_w, button_h):
    """True for a triangle that points right, near the middle of the button."""
    if not 0.04 < cv2.contourArea(shape) / (button_w * button_h) < 0.35:
        return False
    corners = cv2.approxPolyDP(shape, 0.045 * cv2.arcLength(shape, True), True).reshape(-1, 2)
    if len(corners) != 3:
        return False
    x, y, w, h = cv2.boundingRect(shape)
    if not (0.60 < w / h < 1.60 and 0.30 < (x + w / 2) / button_w < 0.70
            and 0.20 < (y + h / 2) / button_h < 0.80):
        return False
    tip = corners[:, 0].argmax()
    base = np.delete(corners, tip, axis=0)
    return bool(abs(int(base[0, 0]) - int(base[1, 0])) < w * 0.25
                and corners[tip, 0] - base[:, 0].max() > w * 0.60
                and abs(corners[tip, 1] - base[:, 1].mean()) < h * 0.25)


def find_replay_button(frame):
    """Game over: a big gold button with a white triangle. Return its position or None."""
    height, width = frame.shape[:2]
    blue, green, red = cv2.split(frame)
    gold = ((red > 220) & (green > 130) & (green < 225) & (blue < 125)).astype(np.uint8) * 255
    gold[:int(height * 0.65)] = 0
    best_area, best_point = 0, None
    for contour in cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.12 < w / width < 0.40 and 0.06 < h / height < 0.25 and 1.3 < w / h < 4.5
                and 0.30 < (x + w / 2) / width < 0.70):
            continue
        for shape in white_shapes(frame[y:y + h, x:x + w]):
            area = cv2.contourArea(shape)
            if area > best_area and is_play_triangle(shape, w, h):
                sx, sy, sw, sh = cv2.boundingRect(shape)
                best_area = area
                best_point = ((x + sx + sw / 2) / width, (y + sy + sh / 2) / height)
    return best_point


def has_pause_button(frame):
    """Playing: two white bars on a light blue button, in the top right corner."""
    height, width = frame.shape[:2]
    left = int(width * 0.85)
    corner = frame[:int(height * 0.30), left:]
    blue, green, red = cv2.split(corner)
    cyan = (blue > 180) & (green > 130) & (red < 160)
    bars = []
    for shape in white_shapes(corner):
        x, y, w, h = cv2.boundingRect(shape)
        if (0.005 < w / width < 0.025 and 0.022 < h / height < 0.085 and 1.45 < h / w < 5
                and cv2.contourArea(shape) > 0.65 * w * h
                and 0.89 < (left + x + w / 2) / width < 0.98
                and 0.07 < (y + h / 2) / height < 0.27):
            bars.append((x, y, w, h))
    bars.sort()
    return any(is_pause(a, b, cyan) for i, a in enumerate(bars) for b in bars[i + 1:])


def is_pause(bar1, bar2, cyan):
    """Two bars of the same size, side by side, with light blue between and around them."""
    (x1, y1, w1, h1), (x2, y2, w2, h2) = bar1, bar2
    w, h = (w1 + w2) / 2, (h1 + h2) / 2
    distance = (x2 + w2 / 2) - (x1 + w1 / 2)
    if not (0.75 < w1 / w2 < 1.34 and 0.8 < h1 / h2 < 1.25 and 0.9 * w < distance < 2.8 * w
            and abs((y1 + h1 / 2) - (y2 + h2 / 2)) < 0.15 * h):
        return False
    between = cyan[max(y1, y2):min(y1 + h1, y2 + h2), x1 + w1:x2]
    if between.size == 0:
        return False
    side, up = round(w), round(h * 0.65)
    around = cyan[max(0, min(y1, y2) - up):max(y1 + h1, y2 + h2) + up,
                  max(0, x1 - side):x2 + w2 + side]
    return bool(between.mean() > 0.75 and around.mean() > 0.30)
