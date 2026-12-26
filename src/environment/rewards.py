"""Check if a move really worked, and give the agent its reward."""
import numpy as np
from src.perception.state_extractor import center, feet
from src.settings import BACKWARD, LOG, MAX_GAP, SCREEN_TO_HOPS, WAIT

# What each action should do, in hops: (right, forward)
DIRECTIONS = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}
NEW_ROW_REWARD = 1.0
DEATH_PENALTY = 10.0
BLOCKED_PENALTY = 0.15
IDLE_PENALTY = 0.05              # per second, after 3 seconds without progress
IDLE_SECONDS = 3.0
MAX_IDLE_SECONDS = 12.0          # stop the episode after this long without progress
MAX_STEPS = 600


def log_shift(before, after, size):
    """How far the log under the player moved. None if we lost it."""
    spot = feet(before.player["bbox"])
    under = [d for d in before.objects if d["class"] == LOG
             and d["bbox"][0] <= spot[0] <= d["bbox"][2]
             and d["bbox"][1] <= spot[1] <= d["bbox"][3]]
    logs = [d for d in after.objects if d["class"] == LOG]
    if not under or not logs:
        return None
    old = min(under, key=lambda d: np.linalg.norm(center(d["bbox"]) - spot))
    shifts = [center(d["bbox"]) - center(old["bbox"]) - after.camera_shift for d in logs]
    shift = min(shifts, key=lambda s: np.linalg.norm(s / size))
    return shift if np.linalg.norm(shift / size) <= 0.25 else None


def check_move(before, after, action, frame_shape):
    """Compare two frames. Returns "moved", "blocked" or "unknown"."""
    if (action == WAIT or before.player is None or after.player is None
            or not after.camera_known or not 0 < after.time - before.time <= MAX_GAP):
        return "unknown"
    size = np.array([frame_shape[1], frame_shape[0]], dtype=float)
    shift = feet(after.player["bbox"]) - feet(before.player["bbox"]) - after.camera_shift
    if before.on_log:
        carried = log_shift(before, after, size)
        if carried is None:
            return "unknown"
        shift = shift - carried
    hops = SCREEN_TO_HOPS @ (shift / size)
    x, y = DIRECTIONS[action]
    along, across = hops @ (x, y), abs(hops[0] * y - hops[1] * x)
    if 0.35 <= along <= 1.65 and across < 0.6 and np.linalg.norm(hops) <= 2:
        return "moved"
    return "blocked" if np.linalg.norm(hops) < 0.35 else "unknown"


class Progress:
    """Counts rows, failed moves and rewards during one game."""

    def __init__(self):
        self.reset(0.0)

    def reset(self, now, keep_rows=False):
        if not keep_rows:
            self.row = self.best_row = 0
        self.steps = 0
        self.last_time = self.last_progress = now
        self.failed = np.zeros(4, dtype=int)             # failed moves for each direction
        self.blocked_until = np.zeros(4, dtype=int)

    def action_mask(self, player_visible):
        """Which actions can we use now? A blocked direction is closed for 3 steps."""
        moves = (self.steps >= self.blocked_until) & player_visible
        return np.append(moves, True)                    # waiting is always possible

    def blocked(self):
        return np.clip(self.failed / 2, 0, 1)

    def idle(self, now):
        return max(0.0, now - self.last_progress)

    def update(self, before, after, action, frame_shape, died, lost_sight):
        """Return the reward for one action."""
        now, reward = after.time, 0.0
        self.steps += 1
        result = "unknown" if lost_sight else check_move(before, after, action, frame_shape)
        if result == "moved":
            self.failed[:] = self.blocked_until[:] = 0
            self.row += DIRECTIONS[action][1]
            if self.row > self.best_row:
                self.best_row = self.row
                self.last_progress = now
                reward += NEW_ROW_REWARD
        elif result == "blocked":
            self.failed[action] += 1
            if self.failed[action] >= 2:
                self.blocked_until[action] = self.steps + 3
            reward -= BLOCKED_PENALTY * min(4, self.failed[action])
        elif action == BACKWARD:
            self.row -= 1                                # it probably worked, so count it
        if died:
            reward -= DEATH_PENALTY
        elif after.player is not None:
            idle_start = max(self.last_time, self.last_progress + IDLE_SECONDS)
            reward -= IDLE_PENALTY * max(0.0, now - idle_start)
        self.last_time = now
        return float(reward)

    def should_stop(self, now):
        return self.steps >= MAX_STEPS or self.idle(now) >= MAX_IDLE_SECONDS
