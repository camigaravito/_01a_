# src/agents/dqn.py
from __future__ import annotations
from dataclasses import dataclass
import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

@dataclass
class DQNConfig:
    obs_dim: int
    n_actions: int
    gamma: float = 0.99
    lr: float = 1e-3
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay: int = 10_000  # pasos de decaimiento
    target_update: int = 1000
    device: str = "cpu"
    hidden: int = 128

class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class DQNAgent:
    def __init__(self, cfg: DQNConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.q = QNet(cfg.obs_dim, cfg.n_actions, cfg.hidden).to(self.device)
        self.targ = QNet(cfg.obs_dim, cfg.n_actions, cfg.hidden).to(self.device)
        self.targ.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.step_count = 0

    def epsilon(self) -> float:
        t = self.step_count
        eps = self.cfg.eps_end + (self.cfg.eps_start - self.cfg.eps_end) * np.exp(-t / max(1, self.cfg.eps_decay))
        return float(eps)

    def act(self, obs: np.ndarray) -> int:
        eps = self.epsilon()
        if random.random() < eps:
            return random.randrange(self.cfg.n_actions)
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.q(x)
            return int(q.argmax(dim=-1).item())

    def update(self, batch: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple]) -> float:
        s, a, r, s2, d, _ = batch
        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.long, device=self.device)
        r = torch.tensor(r, dtype=torch.float32, device=self.device)
        s2 = torch.tensor(s2, dtype=torch.float32, device=self.device)
        d = torch.tensor(d, dtype=torch.float32, device=self.device)

        # Q(s,a)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        # y = r + (1-d)*gamma*max_a' Q_target(s',a')
        with torch.no_grad():
            q_next = self.targ(s2).max(dim=1).values
            y = r + (1.0 - d) * self.cfg.gamma * q_next

        loss = nn.functional.mse_loss(q_sa, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

        self.step_count += 1
        if self.step_count % self.cfg.target_update == 0:
            self.targ.load_state_dict(self.q.state_dict())

        return float(loss.item())
