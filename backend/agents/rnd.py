# src/agents/rnd.py
from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

class RND(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        embed_dim: int = 32,
        hidden: int = 64,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.target = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, embed_dim)
        ).to(self.device)
        for p in self.target.parameters():
            p.requires_grad = False

        self.predictor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, embed_dim)
        ).to(self.device)

        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss(reduction="mean")

    @torch.no_grad()
    def intrinsic_reward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        obs: Tensor [B, obs_dim] o [obs_dim], en rango [0,1] recomendado.
        return: Tensor [B] con el error por muestra.
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(self.device).float()
        tgt = self.target(obs)
        pred = self.predictor(obs)
        err = (tgt - pred).pow(2).mean(dim=-1)
        return err

    def update(self, obs: torch.Tensor) -> float:
        """
        Entrena la red predictora para aproximar la red objetivo.
        obs: Tensor [B, obs_dim]
        return: loss escalar (float)
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        obs = obs.to(self.device).float()
        with torch.no_grad():
            tgt = self.target(obs)
        pred = self.predictor(obs)
        loss = self.loss_fn(pred, tgt)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return float(loss.item())
