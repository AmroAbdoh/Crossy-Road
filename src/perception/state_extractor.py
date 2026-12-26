"""Turn the detected objects into the 159 numbers that the agent reads.

11 numbers about the player
+ 4 object types x 4 nearest objects x 9 numbers = 144
+ 4 blocked directions (filled in by the environment)
The agent was trained with this exact order, so changing it means training again.
"""
from dataclasses import dataclass
import numpy as np
from src.settings import (CAR, LILY, LOG, MAX_GAP, PLATFORM_CONFIDENCE, PLAYER, PLAYER_CONFIDENCE,
                          SCREEN_TO_HOPS, TRAIN_LIGHT)

OBJECT_TYPES = (CAR, LOG, LILY, TRAIN_LIGHT)
OBJECTS_PER_TYPE = 4
STATE_SIZE = 11 + len(OBJECT_TYPES) * OBJECTS_PER_TYPE * 9 + 4
IDLE = 9                         # position of "time without progress" in the state
BLOCKED = slice(-4, None)        # position of the blocked directions in the state
WARNING_SECONDS = 5.0            # how long we remember a train light


def center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def feet(box):
    """The point where the player stands."""
    return np.array([(box[0] + box[2]) / 2, box[1] + 0.9 * (box[3] - box[1])])


@dataclass
class Observation:
    state: np.ndarray            # the 159 numbers
    player: dict | None
    detections: list             # everything YOLO found
    objects: list                # cars, logs, lily pads and train lights, with their speed
    time: float
    camera_shift: np.ndarray
    camera_known: bool
    on_log: bool


class StateExtractor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.last_warning = None

    def observe(self, detections, frame_shape, now, camera_shift, camera_known):
        size = np.array([frame_shape[1], frame_shape[0]], dtype=float)
        player = self.find_player(detections, size, now)
        objects = self.add_speed(detections, size, now, camera_shift, camera_known)
        spot = feet(player["bbox"]) if player else size / 2
        on_log = self.stands_on(LOG, player, spot, objects)
        on_lily = self.stands_on(LILY, player, spot, objects)

        if any(d["class"] == TRAIN_LIGHT for d in detections):
            self.last_warning = now
        warning = 0.0
        if self.last_warning is not None:
            warning = max(0.0, 1 - (now - self.last_warning) / WARNING_SECONDS)

        numbers = [0.0] * 8
        if player:
            x1, y1, x2, y2 = player["bbox"]
            numbers = [1, player["conf"], *(spot / size), (x2 - x1) / size[0],
                       (y2 - y1) / size[1], on_log, on_lily]
        numbers += [camera_known, 0.0, warning]          # 0.0 is the IDLE position
        for kind in OBJECT_TYPES:
            numbers += self.nearest_objects(kind, objects, spot, size)
        numbers += [0.0] * 4                             # the BLOCKED positions

        self.previous = Observation(np.array(numbers, dtype=np.float32), player, detections,
                                    objects, now, camera_shift, camera_known, on_log)
        return self.previous

    def find_player(self, detections, size, now):
        players = [d for d in detections if d["class"] == PLAYER]
        sure = [d for d in players if d["conf"] >= PLAYER_CONFIDENCE]
        old = self.previous
        if not (old and old.player and now - old.time <= MAX_GAP):
            return max(sure, key=lambda d: d["conf"], default=None)

        # We know where the player was, so accept a weaker detection close to that place.
        def distance(d):
            return np.linalg.norm((center(d["bbox"]) - center(old.player["bbox"])) / size)
        near = [d for d in players if d["conf"] < PLAYER_CONFIDENCE and distance(d) < 0.08]
        return max(sure + near, key=lambda d: d["conf"] - min(0.5, distance(d)), default=None)

    def add_speed(self, detections, size, now, camera_shift, camera_known):
        """Match every object with the previous frame to measure its speed."""
        seconds = now - self.previous.time if self.previous else 0
        can_measure = camera_known and 0 < seconds <= MAX_GAP
        old_objects = list(self.previous.objects) if can_measure else []
        objects = []
        for d in detections:
            if d["class"] == PLAYER:
                continue
            best, best_move = None, None
            for i, old in enumerate(old_objects):
                if old is None or old["class"] != d["class"]:
                    continue
                move = (center(d["bbox"]) - center(old["bbox"]) - camera_shift) / size
                # Cars and logs stay in their row, so ignore matches from another row.
                if d["class"] in (CAR, LOG) and abs((SCREEN_TO_HOPS @ move)[1]) >= 0.45:
                    continue
                if best is None or np.linalg.norm(move) < np.linalg.norm(best_move):
                    best, best_move = i, move
            known = best is not None and bool(np.linalg.norm(best_move) < 0.25)
            if known:
                old_objects[best] = None                 # each old object is used once
            speed = best_move / seconds if known else np.zeros(2)
            objects.append({**d, "speed": speed, "speed_known": known})
        return objects

    def stands_on(self, kind, player, spot, objects):
        if player is None:
            return False
        extra = (player["bbox"][3] - player["bbox"][1]) * 0.15
        for d in objects:
            x1, y1, x2, y2 = d["bbox"]
            if (d["class"] == kind and d["conf"] >= PLATFORM_CONFIDENCE
                    and x1 <= spot[0] <= x2 and y1 - extra <= spot[1] <= y2 + extra):
                return True
        return False

    def nearest_objects(self, kind, objects, spot, size):
        """9 numbers for each of the 4 nearest objects. Empty places are zeros."""
        found = sorted((d for d in objects if d["class"] == kind), key=lambda d: (
            np.linalg.norm((center(d["bbox"]) - spot) / size), -d["conf"], d["bbox"]))
        numbers = []
        for d in found[:OBJECTS_PER_TYPE]:
            x1, y1, x2, y2 = d["bbox"]
            offset = np.clip((center(d["bbox"]) - spot) / size, -1, 1)
            speed = np.clip(d["speed"], -2, 2) / 2
            numbers += [1, *offset, (x2 - x1) / size[0], (y2 - y1) / size[1],
                        *speed, d["speed_known"], d["conf"]]
        return numbers + [0.0] * (OBJECTS_PER_TYPE * 9 - len(numbers))
