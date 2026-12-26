"""Check every move before we do it: will a car hit us, or will we drown?

The agent proposes a move. This file gives each move a risk number, and changes
the agent's choice when it is dangerous. A risk of 1 or more means "not safe".
Distances here are measured in hops: (right, forward).
"""
from dataclasses import dataclass
import time
import numpy as np
from src.perception.state_extractor import feet
from src.perception.terrain import Terrain
from src.settings import (BACKWARD, CAR, FORWARD, HOPS_TO_SCREEN, LEFT, LILY, LOG, MAX_GAP,
                          PLATFORM_CONFIDENCE, RIGHT, RIGHT_HOP, SCREEN_TO_HOPS, STEP_SECONDS,
                          TRAIN_LIGHT, WAIT)

MOVES = np.array([(0, 1), (0, -1), (-1, 0), (1, 0), (0, 0)], dtype=float)
HOP_SECONDS = 0.18               # how long one hop takes
TAP_DELAY = 0.08                 # time between our command and the hop
PLAYER_SIZE = 0.22               # half of the player's width
SEARCH_SECONDS = 1.5             # wait this long at a river before moving sideways


@dataclass
class Thing:
    """A detected object, measured in hops from the player."""
    kind: int
    position: np.ndarray
    speed: np.ndarray
    speed_known: bool
    half_length: float
    is_platform: bool            # a log or lily pad that we can stand on

    def at(self, seconds):
        return self.position + self.speed * seconds


def to_thing(d, player_feet, size, fresh):
    x1, y1, x2, y2 = np.array(d["bbox"]) / np.tile(size, 2)
    slope = RIGHT_HOP[1] / RIGHT_HOP[0]                  # roads are drawn at an angle
    ground = np.array([(x1 + x2) / 2, y2 - (x2 - x1) * slope / 2 - (y2 - y1) * 0.12])
    speed = SCREEN_TO_HOPS @ d["speed"] if fresh else np.zeros(2)
    if d["class"] in (CAR, LOG):
        speed[1] = 0                                     # they only move along their row
    return Thing(d["class"], SCREEN_TO_HOPS @ (ground - player_feet), speed,
                 d["speed_known"] and fresh, max(0.2, (x2 - x1) / RIGHT_HOP[0] / 2),
                 d["class"] in (LOG, LILY) and d["conf"] >= PLATFORM_CONFIDENCE)


def part_inside(start, end, half_size):
    """How much (0 to 1) of the path from start to end is inside a box around (0, 0)?
    Returns None if the path never touches the box."""
    enter, leave = 0.0, 1.0
    for position, move, half in zip(start, end - start, half_size):
        if abs(move) < 1e-9:
            if abs(position) > half:
                return None
        else:
            a, b = sorted(((-half - position) / move, (half - position) / move))
            enter, leave = max(enter, a), min(leave, b)
            if enter > leave:
                return None
    return leave - enter


def lands_on_platform(things, spot, seconds):
    for thing in things:
        if thing.is_platform:
            dx, dy = np.abs(spot - thing.at(seconds))
            if dx < max(0.1, thing.half_length - PLAYER_SIZE) and dy < 0.43:
                return True
    return False


def car_risk(car, start, landing, final, delay, arrive, end):
    """Follow the player and the car: first during the hop, then until our next move."""
    margin = 0 if car.speed_known else 0.65 + min(2.0, 3 * delay)   # unknown speed: stay away
    half_size = (car.half_length + PLAYER_SIZE + margin, 0.42 + PLAYER_SIZE)
    hop = part_inside(start - car.at(delay), landing - car.at(arrive), half_size)
    stay = part_inside(landing - car.at(arrive), final - car.at(end), half_size)
    if hop is None and stay is None:
        return 0.0
    seconds_in_danger = (hop or 0) * (arrive - delay) + (stay or 0) * (end - arrive)
    return (2.0 if car.speed_known else 2.2) + min(0.7, seconds_in_danger * 0.75)


class SafetyCheck:
    def __init__(self):
        self.reset()

    def reset(self):
        self.blocked_since = None
        self.side = LEFT                                 # next direction to search at a river
        self.water_ahead = False

    def check(self, env):
        """Risks for the current moment of the game."""
        age = time.monotonic() - env.observation.time
        return self.find_risks(env.observation, env.frame, age, env.look_seconds + STEP_SECONDS)

    def find_risks(self, observation, frame, age, loop_seconds):
        """age = how old the frame is, loop_seconds = time until our next decision."""
        self.water_ahead = False
        if observation.player is None:
            return np.array([3.0, 3.0, 3.0, 3.0, 0.0])
        size = np.array([frame.shape[1], frame.shape[0]], dtype=float)
        player_feet = feet(observation.player["bbox"]) / size
        fresh = age <= MAX_GAP
        things = [to_thing(d, player_feet, size, fresh) for d in observation.objects]
        terrain = Terrain(frame, observation.detections)

        drift = np.zeros(2)                              # a log carries the player with it
        for thing in things:
            dx, dy = np.abs(thing.position)
            if thing.is_platform and dx < thing.half_length and dy < 0.48:
                drift = thing.speed
                break

        delay = age + TAP_DELAY                          # when the hop starts
        arrive = delay + HOP_SECONDS                     # when we land
        end = delay + max(0.4, min(1.5, loop_seconds))   # when we can move again
        risks = []
        for action, move in enumerate(MOVES):
            final = move + drift * (end if action == WAIT else delay)
            landing = drift * arrive if action == WAIT else final
            point = player_feet + HOPS_TO_SCREEN @ final
            ground = terrain.kind(point)
            risk = 0.15 if ground == "unknown" else 0.0
            if not (0.035 < point[0] < 0.965 and 0.23 < point[1] < 0.96):
                risk = 4.0                               # out of the screen
            if ground == "water" and not lands_on_platform(
                    things, final, end if action == WAIT else arrive):
                risk = max(risk, 3.0)                    # we would drown
                self.water_ahead |= action == FORWARD
            if action == FORWARD and ground == "road":
                # Do not enter a road when there is only water behind it.
                after = final + MOVES[FORWARD]
                if (terrain.kind(player_feet + HOPS_TO_SCREEN @ after) == "water"
                        and not lands_on_platform(things, after, end + HOP_SECONDS)):
                    risk = max(risk, 1.4)
                    self.water_ahead = True
            for thing in things:
                if thing.kind == TRAIN_LIGHT and abs(final[1] - thing.position[1]) < 0.65:
                    risk = max(risk, 3.2)                # a train is coming
                elif thing.kind == CAR:
                    risk = max(risk, car_risk(thing, drift * delay, landing, final,
                                              delay, arrive, end))
            if not fresh and action != WAIT:
                risk = max(risk, 3.5)                    # the frame is too old to trust
            risks.append(round(float(risk), 3))
        return np.array(risks)

    def allowed(self, risks, mask):
        """The safe moves. If nothing is safe, only the least dangerous move."""
        safe = mask & (risks < 1)
        if not safe.any():
            safe[np.where(mask, risks, np.inf).argmin()] = True
        return safe

    def choose(self, proposal, risks, mask, now):
        """Return the agent's move, or a safer one."""
        allowed = self.allowed(risks, mask)
        forward_clear = allowed[FORWARD] and risks[FORWARD] < 1
        must_leave = risks[WAIT] >= 1                    # staying here is dangerous
        path_blocked = not mask[FORWARD]                 # for example, a tree in front of us
        if forward_clear:
            self.blocked_since = None
        elif self.blocked_since is None:
            self.blocked_since = now

        if allowed[proposal] and not (proposal == WAIT and (must_leave or path_blocked)):
            return proposal
        if forward_clear:
            return FORWARD
        other_side = LEFT + RIGHT - self.side
        if allowed[WAIT] and not must_leave and not path_blocked:
            # Waiting is safe. At a river, step sideways sometimes to find a log.
            sides = [side for side in (self.side, other_side) if allowed[side]]
            if self.water_ahead and now - self.blocked_since >= SEARCH_SECONDS and sides:
                self.blocked_since = now
                self.side = LEFT + RIGHT - sides[0]
                return sides[0]
            return WAIT
        options = [a for a in (FORWARD, self.side, other_side, BACKWARD, WAIT) if allowed[a]]
        action = min(options, key=lambda a: risks[a])
        if action in (LEFT, RIGHT):
            self.side = LEFT + RIGHT - action
        return action
