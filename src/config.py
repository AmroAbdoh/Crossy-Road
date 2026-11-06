"""Validated configuration and paths independent of the working directory."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import json
import math

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OBSERVATION_VERSION = "relative_objects_v2"
ACTION_NAMES = ("forward", "backward", "left", "right", "wait")


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class ControlConfig:
    adb_path: str = "adb"
    device_id: str = "emulator-5554"
    command_timeout: float = 10.0
    capture_timeout: float = 15.0
    capture_attempts: int = 3
    capture_retry_seconds: float = 0.5
    capture_format: str = "png"
    input_mode: str = "swipe"
    tap_point: tuple = (0.47, 0.76)
    restart_point: tuple = (0.58, 0.865)
    swipe_distance: float = 0.12
    swipe_duration_ms: int = 80
    step_seconds: float = 0.22
    wait_seconds: float = 0.06
    urgent_step_seconds: float = 0.14
    lateral_step_seconds: float = 0.42
    reset_seconds: float = 1.5
    reset_timeout: float = 12.0
    reset_recovery_timeout: float = 120.0
    reset_retry_seconds: float = 3.0
    reset_max_attempts: int = 3


@dataclass
class PerceptionConfig:
    model_path: str = "models/crossy_yolo.pt"
    confidence: float = 0.20
    player_confidence: float = 0.60
    car_confidence: float = 0.30
    log_confidence: float = 0.50
    support_confidence: float = 0.60
    image_size: int = 640
    device: str = "cpu"
    nearest_objects: int = 4
    # Estimated normalized displacement of one hop in the landscape classic world.
    forward_vector: tuple = (0.02325, -0.1085)
    right_vector: tuple = (0.0725, 0.0315)
    player_foot_fraction: float = 0.9
    min_motion_tracks: int = 12
    max_tracking_gap: float = 1.5
    warning_history_seconds: float = 5.0


@dataclass
class EnvironmentConfig:
    missing_player_frames: int = 4
    missing_player_seconds: float = 1.2
    blocked_attempts: int = 2
    blocked_cooldown_steps: int = 3
    movement_threshold: float = 0.35
    stagnation_seconds: float = 3.0
    max_stagnation_seconds: float = 12.0
    max_episode_seconds: float = 180.0
    max_episode_steps: int = 600
    progress_reward: float = 1.0
    death_penalty: float = 10.0
    blocked_penalty: float = 0.15
    stagnation_penalty_per_second: float = 0.05
    survival_reward_per_second: float = 0.02


@dataclass
class AgentConfig:
    hidden_size: int = 128
    gamma: float = 0.99
    learning_rate: float = 0.0003
    replay_capacity: int = 50000
    batch_size: int = 64
    learning_starts: int = 1000
    train_every: int = 4
    target_tau: float = 0.005
    gradient_clip: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20000
    seed: int = 42
    device: str = "cpu"
    model_path: str = "models/crossy_ddqn_v2.pt"


@dataclass
class RuntimeConfig:
    cpu_threads: int = 4
    opencv_threads: int = 1


@dataclass
class AssistanceConfig:
    prediction_seconds: float = 0.40
    hop_seconds: float = 0.18
    input_latency_seconds: float = 0.08
    player_radius: float = 0.22
    unknown_car_margin: float = 0.65
    river_search_seconds: float = 1.5


@dataclass
class Config:
    control: ControlConfig = field(default_factory=ControlConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    assistance: AssistanceConfig = field(default_factory=AssistanceConfig)

    def validate(self):
        for section in (self.control, self.perception, self.environment, self.agent, self.runtime, self.assistance):
            for item in fields(section):
                value = getattr(section, item.name)
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise ValueError(f"{item.name} must be finite")
        for name in ("tap_point", "restart_point"):
            point = getattr(self.control, name)
            if len(point) != 2 or not all(math.isfinite(v) and 0 < v < 1 for v in point):
                raise ValueError(f"{name} must contain two fractions between 0 and 1")
        if self.control.input_mode not in {"swipe", "keys"}:
            raise ValueError("input_mode must be swipe or keys")
        if not 0 < self.control.swipe_distance < 0.3:
            raise ValueError("swipe_distance must be between 0 and 0.3")
        for name in ("command_timeout", "step_seconds", "reset_timeout"):
            if getattr(self.control, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.control.capture_timeout <= 0 or self.control.capture_retry_seconds < 0:
            raise ValueError("capture_timeout must be positive and capture_retry_seconds nonnegative")
        if self.control.capture_format not in {"png","gzip"}:
            raise ValueError("capture_format must be png or gzip")
        if not isinstance(self.control.capture_attempts, int) or not 1 <= self.control.capture_attempts <= 5:
            raise ValueError("capture_attempts must be an integer from 1 to 5")
        if self.control.reset_seconds < 0 or self.control.swipe_duration_ms < 1:
            raise ValueError("Invalid reset or swipe duration")
        if not 0 < self.control.wait_seconds <= self.control.step_seconds or not 0 < self.control.urgent_step_seconds <= self.control.step_seconds:
            raise ValueError("wait_seconds and urgent_step_seconds must be positive and at most step_seconds")
        if self.control.lateral_step_seconds<=0:
            raise ValueError("lateral_step_seconds must be positive")
        for name in ("cpu_threads", "opencv_threads"):
            value = getattr(self.runtime, name)
            if not isinstance(value, int) or value < 1 or value > 32:
                raise ValueError(f"{name} must be an integer from 1 to 32")
        assist = self.assistance
        if not 0 < assist.hop_seconds <= assist.prediction_seconds <= 2:
            raise ValueError("Require 0 < hop_seconds <= prediction_seconds <= 2")
        if assist.input_latency_seconds < 0 or not 0 < assist.player_radius < 0.5 or assist.unknown_car_margin < 0 or assist.river_search_seconds <= 0:
            raise ValueError("Invalid assistance parameters")
        if self.control.reset_recovery_timeout < self.control.reset_timeout or self.control.reset_retry_seconds <= 0:
            raise ValueError("Recovery timeout must be at least reset_timeout; reset_retry_seconds must be positive")
        if not isinstance(self.control.reset_max_attempts, int) or self.control.reset_max_attempts < 1:
            raise ValueError("reset_max_attempts must be a positive integer")
        p, e, a = self.perception, self.environment, self.agent
        if not 0 < p.confidence <= p.player_confidence <= 1:
            raise ValueError("Require 0 < confidence <= player_confidence <= 1")
        if not p.confidence <= p.car_confidence <= 1 or not p.confidence <= p.log_confidence <= p.support_confidence <= 1:
            raise ValueError("Class thresholds must exceed inference confidence; support_confidence must exceed log_confidence")
        if not 1 <= p.nearest_objects <= 16 or p.image_size < 32:
            raise ValueError("Invalid object count or image size")
        if not 0 < p.player_foot_fraction <= 1 or p.max_tracking_gap <= 0 or p.min_motion_tracks < 3 or p.warning_history_seconds <= 0:
            raise ValueError("Invalid perception tracking parameters")
        for vector in (p.forward_vector, p.right_vector):
            if len(vector) != 2 or not all(math.isfinite(v) and abs(v) < 0.5 for v in vector):
                raise ValueError("Hop vectors must contain two finite normalized offsets")
        determinant = p.right_vector[0] * p.forward_vector[1] - p.forward_vector[0] * p.right_vector[1]
        if abs(determinant) < 1e-5:
            raise ValueError("Forward and right hop vectors must be independent")
        for name in ("missing_player_frames", "blocked_attempts", "blocked_cooldown_steps", "max_episode_steps"):
            if getattr(e, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0 < e.movement_threshold < 1:
            raise ValueError("movement_threshold must be between 0 and 1")
        if not 0 < e.stagnation_seconds < e.max_stagnation_seconds <= e.max_episode_seconds:
            raise ValueError("Require 0 < stagnation < max stagnation <= episode duration")
        if e.missing_player_seconds <= 0:
            raise ValueError("missing_player_seconds must be positive")
        for name in ("progress_reward", "death_penalty", "blocked_penalty", "stagnation_penalty_per_second", "survival_reward_per_second"):
            if getattr(e, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("nearest_objects", "image_size", "min_motion_tracks"):
            if not isinstance(getattr(p, name), int):
                raise ValueError(f"{name} must be an integer")
        for name in ("missing_player_frames", "blocked_attempts", "blocked_cooldown_steps", "max_episode_steps"):
            if not isinstance(getattr(e, name), int):
                raise ValueError(f"{name} must be an integer")
        for name in ("hidden_size", "replay_capacity", "batch_size", "learning_starts", "train_every", "epsilon_decay_steps", "seed"):
            if not isinstance(getattr(a, name), int):
                raise ValueError(f"{name} must be an integer")
        if not 0 <= a.gamma <= 1 or not 0 < a.target_tau <= 1:
            raise ValueError("Invalid gamma or target_tau")
        if not 0 <= a.epsilon_end <= a.epsilon_start <= 1:
            raise ValueError("Invalid epsilon schedule")
        if not 1 <= a.batch_size <= a.learning_starts <= a.replay_capacity:
            raise ValueError("Require batch_size <= learning_starts <= replay_capacity")
        if min(a.hidden_size, a.train_every, a.epsilon_decay_steps) < 1 or min(a.learning_rate, a.gradient_clip) <= 0:
            raise ValueError("Invalid DQN optimization parameters")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path=None):
    config = Config()
    if path:
        data = json.loads(project_path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(Config)}
        if unknown:
            raise ValueError(f"Unknown configuration sections: {sorted(unknown)}")
        for name, values in data.items():
            section = getattr(config, name)
            if not isinstance(values, dict):
                raise ValueError(f"{name} must be an object")
            unknown = set(values) - {f.name for f in fields(section)}
            if unknown:
                raise ValueError(f"Unknown {name} settings: {sorted(unknown)}")
            for key, value in values.items():
                setattr(section, key, value)
    return config.validate()
