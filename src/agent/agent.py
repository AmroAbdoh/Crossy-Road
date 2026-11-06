"""Batched Double DQN; epsilon is scheduled by environment interactions."""
from collections import deque
from dataclasses import asdict
from pathlib import Path
import os
import random
import tempfile
import numpy as np
import torch
from torch import nn
from src.config import AgentConfig, Config, OBSERVATION_VERSION, project_path
from src.agent.replay import encode_replay, decode_replay
from src.agent.credit import TRANSITION_VERSION, repair_visibility_credit


class DQNAgent:
    CHECKPOINT_VERSION = 2

    def __init__(self, state_size, action_size=5, model_path=None, *, config=None,
                 observation_names=None, resume=True, require_checkpoint=False):
        self.config = config or AgentConfig()
        Config(agent=self.config).validate()
        self.state_size, self.action_size = int(state_size), int(action_size)
        if self.state_size < 1 or self.action_size < 1:
            raise ValueError("State and action sizes must be positive")
        self.observation_names = tuple(observation_names or (f"feature_{i}" for i in range(state_size)))
        if len(self.observation_names) != self.state_size:
            raise ValueError("Observation schema does not match state_size")
        self.model_path = project_path(model_path or self.config.model_path)
        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use cpu or auto")
        self.rng = random.Random(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.model = self.build_model().to(self.device)
        self.target_model = self.build_model().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
        self.target_model.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.memory = deque(maxlen=self.config.replay_capacity)
        self.saved_replay_count = 0
        self.replay_was_restored = False
        self.evaluation_only = require_checkpoint
        self.replay_credit_repair = None
        self.credit_repair_started_at = None
        self.loaded_transition_version = TRANSITION_VERSION
        self.behavior_mode = "dqn"
        self.environment_steps = self.learning_steps = self.episodes = 0
        if self.model_path.is_file() and resume:
            self.load(self.model_path, restore_replay=not require_checkpoint)
        elif require_checkpoint:
            raise FileNotFoundError(f"Trained v2 checkpoint not found: {self.model_path}. Train the new agent first.")
        elif self.model_path.is_file():
            raise FileExistsError("Refusing to overwrite an existing checkpoint with a fresh agent; choose another model path")

    def build_model(self):
        size = self.config.hidden_size
        return nn.Sequential(nn.Linear(self.state_size, size), nn.ReLU(),
                             nn.Linear(size, size), nn.ReLU(), nn.Linear(size, self.action_size))

    @property
    def epsilon(self):
        fraction = min(1.0, self.environment_steps/self.config.epsilon_decay_steps)
        return self.config.epsilon_start + fraction*(self.config.epsilon_end-self.config.epsilon_start)

    @property
    def exploration_rate(self):
        return 1.0 if len(self.memory) < self.config.learning_starts else self.epsilon

    @property
    def warmup_remaining(self):
        return max(0, self.config.learning_starts-len(self.memory))

    def _state(self, value):
        array = np.asarray(value, dtype=np.float32)
        if array.shape != (self.state_size,) or not np.isfinite(array).all():
            raise ValueError(f"State must contain {self.state_size} finite features")
        return array

    def _mask(self, value):
        mask = np.ones(self.action_size, dtype=bool) if value is None else np.asarray(value, dtype=bool)
        if mask.shape != (self.action_size,) or not mask.any():
            raise ValueError("Action mask must have at least one available action")
        return mask

    def act(self, state, *, explore=True, action_mask=None):
        state, mask = self._state(state), self._mask(action_mask)
        if explore and self.rng.random() < self.exploration_rate:
            return int(self.rng.choice(np.flatnonzero(mask).tolist()))
        self.model.eval()
        with torch.inference_mode():
            tensor = torch.as_tensor(state, device=self.device).unsqueeze(0)
            values = self.model(tensor)[0]
            values = values.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf)
            return int(values.argmax().item())

    def remember(self, state, action, reward, next_state, terminated, next_action_mask=None):
        if not isinstance(action, (int, np.integer)) or action not in range(self.action_size):
            raise ValueError("Invalid executed action")
        if not np.isfinite(reward):
            raise ValueError("Reward must be finite")
        self.memory.append((self._state(state).copy(), int(action), float(reward),
                            self._state(next_state).copy(), bool(terminated),
                            self._mask(next_action_mask).copy()))
        self.environment_steps += 1

    def double_dqn_targets(self, next_states, rewards, terminated, masks):
        """Online network selects; frozen target network evaluates the selection."""
        with torch.no_grad():
            online = self.model(next_states).masked_fill(~masks, -torch.inf)
            selected = online.argmax(dim=1, keepdim=True)
            future = self.target_model(next_states).gather(1, selected).squeeze(1)
            return rewards + self.config.gamma*(~terminated).float()*future

    def replay(self, batch_size=None, *, force=False):
        size = batch_size or self.config.batch_size
        if size < 1:
            raise ValueError("batch_size must be positive")
        if len(self.memory) < max(size, self.config.learning_starts):
            return None
        if not force and self.environment_steps % self.config.train_every:
            return None
        batch = self.rng.sample(list(self.memory), size)
        states, actions, rewards, next_states, terminated, masks = zip(*batch)
        tensor = lambda data, dtype: torch.as_tensor(data, dtype=dtype, device=self.device)
        states = tensor(np.stack(states), torch.float32)
        next_states = tensor(np.stack(next_states), torch.float32)
        actions = tensor(actions, torch.int64)
        rewards = tensor(rewards, torch.float32)
        terminated = tensor(terminated, torch.bool)
        masks = tensor(np.stack(masks), torch.bool)
        self.model.train()
        targets = self.double_dqn_targets(next_states, rewards, terminated, masks)
        values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(values, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss; inspect observations/rewards before continuing")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip,
                                                error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(self.target_model.parameters(), self.model.parameters()):
                target.lerp_(online, self.config.target_tau)
        self.learning_steps += 1
        return {"loss": float(loss.item()), "gradient_norm": float(gradient_norm),
                "q_mean": float(values.detach().mean().item())}

    def save(self, path=None):
        if self.evaluation_only:
            raise RuntimeError("Evaluation cannot save or overwrite the training checkpoint")
        destination = project_path(path) if path is not None else self.model_path
        if destination.resolve() == project_path("models/crossy_dqn3.pt").resolve():
            raise ValueError("The original three-feature checkpoint is preserved; choose a v2 model path")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": self.CHECKPOINT_VERSION, "observation_version": OBSERVATION_VERSION,
                   "observation_names": self.observation_names, "state_size": self.state_size,
                   "action_size": self.action_size, "agent_config": asdict(self.config),
                   "model": self.model.state_dict(), "target_model": self.target_model.state_dict(),
                   "optimizer": self.optimizer.state_dict(), "environment_steps": self.environment_steps,
                   "learning_steps": self.learning_steps, "episodes": self.episodes,
                   "random_state": self.rng.getstate(), "replay": encode_replay(self.memory),
                   "transition_version": TRANSITION_VERSION,
                   "behavior_mode":self.behavior_mode,
                   "credit_repair_started_at": self.credit_repair_started_at}
        # Atomic replacement protects a valid checkpoint against interrupted writes.
        handle, temporary = tempfile.mkstemp(prefix=destination.name+".", suffix=".tmp", dir=destination.parent)
        os.close(handle)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if Path(temporary).exists():
                Path(temporary).unlink()

    def load(self, path, *, restore_replay=True):
        checkpoint = torch.load(project_path(path), map_location=self.device, weights_only=True)
        self.loaded_transition_version = checkpoint.get("transition_version")
        self.behavior_mode = checkpoint.get("behavior_mode","dqn")
        if checkpoint.get("format_version") != self.CHECKPOINT_VERSION:
            raise ValueError("This is an old/incompatible checkpoint. Preserve it and train models/crossy_ddqn_v2.pt with the richer state.")
        if (checkpoint.get("observation_version") != OBSERVATION_VERSION
                or tuple(checkpoint.get("observation_names", ())) != self.observation_names
                or checkpoint.get("state_size") != self.state_size
                or checkpoint.get("action_size") != self.action_size):
            raise ValueError("Checkpoint observation/action schema differs from the current configuration")
        saved = checkpoint["agent_config"]
        # Device/path are deployment choices; optimization settings must match on resume.
        mismatches = [k for k, v in asdict(self.config).items()
                      if k not in {"device", "model_path"} and saved.get(k) != v]
        if mismatches:
            raise ValueError(f"Checkpoint training configuration differs: {mismatches}. Use its saved settings or a new checkpoint path.")
        self.model.load_state_dict(checkpoint["model"])
        self.target_model.load_state_dict(checkpoint["target_model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.environment_steps = int(checkpoint["environment_steps"])
        self.learning_steps = int(checkpoint["learning_steps"])
        self.episodes = int(checkpoint.get("episodes", 0))
        self.rng.setstate(checkpoint["random_state"])
        self.target_model.eval()
        # Older v2 files have no replay field. Their weights still load, but
        # their already-discarded experience cannot be reconstructed from logs.
        self.memory.clear()
        saved_replay = checkpoint.get("replay")
        transition_version = checkpoint.get("transition_version")
        if transition_version not in {None, TRANSITION_VERSION}:
            raise ValueError("Checkpoint transition semantics are incompatible")
        self.credit_repair_started_at = checkpoint.get("credit_repair_started_at")
        self.replay_credit_repair = None
        self.saved_replay_count = saved_replay.get("count", 0) if isinstance(saved_replay, dict) else 0
        self.replay_was_restored = False
        if restore_replay and saved_replay is not None:
            restored = decode_replay(saved_replay, self.state_size, self.action_size, self.config.replay_capacity)
            if transition_version is None and self.observation_names[0] == "player_visible":
                restored, self.replay_credit_repair = repair_visibility_credit(restored)
                self.credit_repair_started_at = self.learning_steps
            self.memory.extend(restored)
            self.replay_was_restored = True
