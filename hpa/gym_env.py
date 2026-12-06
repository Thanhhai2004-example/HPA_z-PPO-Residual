"""Gymnasium wrapper (flattened history+preview observation) so that off-the-shelf
algorithms (Stable-Baselines3 DDPG / TD3 / SAC / DQN) can be compared on the
*same* observation, action space and reward (Sec. 4.2.2)."""
from collections import deque
import itertools

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .env import QuadAttitudeEnv, EnvConfig


class QuadAttitudeGym(gym.Env):
    metadata = {}

    def __init__(self, cfg: EnvConfig | None = None, discrete_levels: int = 0, seed=None):
        self.cfg = cfg or EnvConfig()
        self.core = QuadAttitudeEnv(self.cfg, seed=seed)
        H, P = self.cfg.H, self.cfg.P
        n = H * 15 + P * 6
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self.discrete_levels = discrete_levels
        if discrete_levels:
            # DQN: joint discretisation of the 3 residual torques (levels^3 actions)
            lv = np.linspace(-1, 1, discrete_levels)
            self._table = np.array(list(itertools.product(lv, lv, lv)), np.float32)
            self.action_space = spaces.Discrete(len(self._table))
        else:
            self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.hist = deque(maxlen=H)

    def _obs(self):
        k = self.core.k
        prev = self.table[k + 1:k + 1 + self.cfg.P]
        return np.concatenate([np.stack(self.hist).ravel(), prev.ravel()]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.core.rng = np.random.default_rng(seed)
        o = self.core.reset()
        self.table = self.core.full_preview_table(self.cfg.max_steps)
        self.hist.clear()
        for _ in range(self.cfg.H):
            self.hist.append(o)
        return self._obs(), {}

    def step(self, action):
        a = self._table[int(action)] if self.discrete_levels else action
        o, r, term, trunc, info = self.core.step(a)
        self.hist.append(o)
        return self._obs(), r, term, trunc, {}
