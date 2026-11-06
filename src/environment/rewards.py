"""Movement evidence and reward bookkeeping, independent of the emulator."""
from dataclasses import dataclass
import numpy as np
from src.perception.state_extractor import LOG, center, foot


@dataclass
class Movement:
    known: bool = False
    successful: bool = False
    blocked: bool = False
    forward: int = 0
    sideways: int = 0


def assess_movement(previous, current, action, frame_shape, config):
    p, e = config.perception, config.environment
    dt = current.timestamp - previous.timestamp
    if (previous.player is None or current.player is None or not current.camera_known
            or not 0 < dt <= p.max_tracking_gap):
        return Movement()
    scale = np.array((frame_shape[1], frame_shape[0]), dtype=float)
    displacement = (foot(current.player["bbox"], p.player_foot_fraction)
                    - foot(previous.player["bbox"], p.player_foot_fraction) - current.camera_shift)
    if previous.on_log:
        anchor = foot(previous.player["bbox"], p.player_foot_fraction)
        supports = [d for d in previous.objects if d["class"] == LOG
                    and d["bbox"][0] <= anchor[0] <= d["bbox"][2]
                    and d["bbox"][1] <= anchor[1] <= d["bbox"][3]]
        if not supports:
            return Movement()
        old = min(supports, key=lambda d: np.linalg.norm(center(d["bbox"])-anchor))
        matches = [d for d in current.objects if d["class"] == LOG]
        if not matches:
            return Movement()
        new = min(matches, key=lambda d: np.linalg.norm((center(d["bbox"])-center(old["bbox"])-current.camera_shift)/scale))
        platform_shift = center(new["bbox"])-center(old["bbox"])-current.camera_shift
        if np.linalg.norm(platform_shift/scale) > 0.25:
            return Movement()
        displacement -= platform_shift
    grid = np.linalg.solve(np.column_stack((p.right_vector, p.forward_vector)), displacement/scale)
    if not np.isfinite(grid).all() or np.linalg.norm(grid) > 2.0:
        return Movement()
    if action == 4:
        return Movement(known=True)
    directions = np.array(((0, 1), (0, -1), (-1, 0), (1, 0)))
    direction = directions[action]
    along = float(np.dot(grid, direction))
    across = float(abs(grid[0]*direction[1]-grid[1]*direction[0]))
    if e.movement_threshold <= along <= 1.65 and across < 0.6:
        return Movement(True, True, False, int(direction[1]), int(direction[0]))
    if np.linalg.norm(grid) < e.movement_threshold:
        return Movement(True, False, True)
    return Movement()  # Ambiguous movement is neither success nor a wall.


class EpisodeTracker:
    def __init__(self, config):
        self.config = config
        self.reset(0.0)

    def reset(self, timestamp):
        self.start_time = self.last_time = self.last_progress_time = timestamp
        self.forward_position = self.furthest_row = 0
        self.steps = self.missing_frames = self.blocked_moves = self.verified_moves = 0
        self.missing_since = None
        self.blocked_counts = np.zeros(4, dtype=int)
        self.blocked_until = np.zeros(4, dtype=int)

    def action_mask(self, player_visible=True):
        mask = np.ones(5, dtype=bool)
        mask[:4] = self.steps >= self.blocked_until
        if not player_visible:
            mask[:4] = False
        return mask

    def blocked_features(self):
        return np.clip(self.blocked_counts / self.config.environment.blocked_attempts, 0, 1)

    def update(self, previous, current, action, frame_shape, game_over=False,
               player_missing_timeout=False, movement_uncertain=False):
        e = self.config.environment
        now = current.timestamp
        dt = max(0.0, now-self.last_time)
        self.steps += 1
        movement = Movement() if movement_uncertain else assess_movement(previous, current, action, frame_shape, self.config)
        new_rows = 0
        if movement.successful:
            self.verified_moves += 1
            self.blocked_counts[:] = 0
            self.blocked_until[:] = 0
            self.forward_position += movement.forward
            new_rows = max(0, self.forward_position-self.furthest_row)
            if new_rows:
                self.furthest_row = self.forward_position
                self.last_progress_time = now
        elif movement.blocked and action < 4:
            self.blocked_moves += 1
            self.blocked_counts[action] += 1
            if self.blocked_counts[action] >= e.blocked_attempts:
                self.blocked_until[action] = self.steps+e.blocked_cooldown_steps
        elif action == 1 and not movement.known:
            # An unobserved retreat may have succeeded. Account for it
            # conservatively so a later observed forward hop cannot farm reward.
            self.forward_position -= 1
        if current.player is None:
            self.missing_frames += 1
            if self.missing_since is None:
                self.missing_since = now
        else:
            self.missing_frames, self.missing_since = 0, None
        terminated = bool(game_over or player_missing_timeout) or (self.missing_frames >= e.missing_player_frames and self.missing_since is not None
                                       and now-self.missing_since >= e.missing_player_seconds)
        idle = max(0.0, now-self.last_progress_time)
        reason = ("game_over_screen" if game_over else "player_missing_timeout") if terminated else None
        truncated = False
        if not terminated:
            if self.steps >= e.max_episode_steps:
                truncated, reason = True, "step_limit"
            elif now-self.start_time >= e.max_episode_seconds:
                truncated, reason = True, "time_limit"
            elif idle >= e.max_stagnation_seconds:
                truncated, reason = True, "no_verified_progress"
        components = {"progress": e.progress_reward*new_rows, "death": -e.death_penalty if terminated else 0.0,
                      "blocked": 0.0, "survival": 0.0, "stagnation": 0.0}
        if movement.blocked and action < 4:
            components["blocked"] = -e.blocked_penalty*min(4, int(self.blocked_counts[action]))
        if current.player is not None and not terminated:
            if idle < e.stagnation_seconds:
                components["survival"] = e.survival_reward_per_second*min(dt, self.config.control.step_seconds*2)
            stalled_duration = max(0.0, now-max(self.last_time, self.last_progress_time+e.stagnation_seconds))
            components["stagnation"] = -e.stagnation_penalty_per_second*stalled_duration
        self.last_time = now
        return float(sum(components.values())), terminated, truncated, {
            "reward_components": components, "movement_known": movement.known,
            "move_successful": movement.successful, "blocked": movement.blocked,
            "new_rows": new_rows, "verified_rows": self.furthest_row,
            "verified_moves": self.verified_moves, "blocked_moves": self.blocked_moves,
            "seconds_without_progress": idle, "survival_seconds": now-self.start_time,
            "terminal_reason": reason, "death_inferred": bool(terminated and not game_over),
        }
