"""The agent: a Double DQN that reads 159 numbers and gives a score to 5 actions."""
from collections import deque
import os
import random
import numpy as np
import torch
from torch import nn
from src.perception.state_extractor import STATE_SIZE
from src.settings import ACTION_NAMES, AGENT_MEMORY, AGENT_MODEL

GAMMA = 0.99                     # how important future rewards are
LEARNING_RATE = 0.0003
BATCH_SIZE = 64
MEMORY_SIZE = 50000
WARMUP = 1000                    # moves to collect before learning starts
LEARN_EVERY = 4                  # learn once every 4 moves
TARGET_SPEED = 0.005             # how fast the target network follows the main one
EPSILON_START, EPSILON_END, EPSILON_STEPS = 1.0, 0.05, 20000
MEMORY_NAMES = ("states", "actions", "rewards", "next_states", "dones", "masks")


def build_model():
    return nn.Sequential(nn.Linear(STATE_SIZE, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, len(ACTION_NAMES)))


class DQNAgent:
    def __init__(self, model_path=AGENT_MODEL, memory_path=AGENT_MEMORY):
        self.model_path, self.memory_path = model_path, memory_path
        self.model, self.target = build_model(), build_model()
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LEARNING_RATE)
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.steps = self.updates = self.games = 0
        if model_path.exists():
            self.load()

    @property
    def epsilon(self):
        """Chance of a random move in training. It goes down as the agent gets experience."""
        if len(self.memory) < WARMUP:
            return 1.0
        done = min(1.0, self.steps / EPSILON_STEPS)
        return EPSILON_START + done * (EPSILON_END - EPSILON_START)

    def act(self, state, mask, explore=False):
        if explore and random.random() < self.epsilon:
            return int(random.choice(np.flatnonzero(mask)))
        with torch.no_grad():
            scores = self.model(torch.as_tensor(state)).numpy()
        return int(np.where(mask, scores, -np.inf).argmax())

    def remember(self, state, action, reward, next_state, done, next_mask):
        self.memory.append((state, action, reward, next_state, done, next_mask))
        self.steps += 1

    def learn(self):
        if len(self.memory) < WARMUP or self.steps % LEARN_EVERY:
            return
        batch = [np.array(column) for column in zip(*random.sample(self.memory, BATCH_SIZE))]
        states, actions, rewards, next_states, dones, masks = map(torch.as_tensor, batch)
        # Double DQN: the main network picks the next action, the target network scores it.
        with torch.no_grad():
            best = self.model(next_states).masked_fill(~masks, -torch.inf).argmax(1, keepdim=True)
            future = self.target(next_states).gather(1, best).squeeze(1)
            goal = rewards.float() + GAMMA * future * ~dones
        scores = self.model(states).gather(1, actions.long().unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(scores, goal)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
        self.optimizer.step()
        with torch.no_grad():
            for old, new in zip(self.target.parameters(), self.model.parameters()):
                old.lerp_(new, TARGET_SPEED)
        self.updates += 1

    def save(self):
        """Write to a temporary file first, so stopping in the middle cannot break the model."""
        temporary = self.model_path.with_name("saving.pt")
        torch.save({"model": self.model.state_dict(), "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "steps": self.steps,
                    "updates": self.updates, "games": self.games}, temporary)
        os.replace(temporary, self.model_path)
        if self.memory:
            temporary = self.memory_path.with_name("saving.npz")
            columns = [np.array(column) for column in zip(*self.memory)]
            np.savez_compressed(temporary, **dict(zip(MEMORY_NAMES, columns)))
            os.replace(temporary, self.memory_path)

    def load(self):
        saved = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(saved["model"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.steps, self.updates, self.games = saved["steps"], saved["updates"], saved["games"]

    def load_memory(self):
        """Only training needs the old experience."""
        if self.memory_path.exists():
            with np.load(self.memory_path) as saved:
                self.memory.extend(zip(*(saved[name] for name in MEMORY_NAMES)))
