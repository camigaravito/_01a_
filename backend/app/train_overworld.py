# src/app/train_overworld.py
from __future__ import annotations
import time
import numpy as np
import torch
from gymnasium import spaces
from src.envs.overworld_env import OverworldEnv
from src.data.replay_buffer import ReplayBuffer
from backend.agents.rnd import RND
from backend.agents.dqn import DQNAgent, DQNConfig

def train_overworld(
    steps: int = 10_000,
    seed: int = 123,
    device: str = "cpu",
    max_no_progress: int = 180,
    replay_capacity: int = 50_000,
    batch_size: int = 64,
    gamma: float = 0.99,
    lr: float = 1e-3,
    eps_start: float = 1.0,
    eps_end: float = 0.05,
    eps_decay: int = 10_000,
    target_update: int = 1000,
    use_rnd: bool = True,
    alpha: float = 0.1,
    rnd_update_every: int = 4,
    log_interval: float = 5.0,
):
    env = OverworldEnv(render_mode=None, max_no_progress=max_no_progress)
    rb = ReplayBuffer(capacity=replay_capacity)
    obs, info = env.reset(seed=seed)

    obs_space = env.observation_space
    act_space = env.action_space
    assert isinstance(obs_space, spaces.Box)
    assert isinstance(act_space, spaces.Discrete)

    obs_dim = int(obs_space.shape[0])
    n_actions = int(act_space.n)

    agent = DQNAgent(DQNConfig(
        obs_dim=obs_dim,
        n_actions=n_actions,
        gamma=gamma,
        lr=lr,
        eps_start=eps_start,
        eps_end=eps_end,
        eps_decay=eps_decay,
        target_update=target_update,
        device=device,
    ))
    rnd = RND(obs_dim=obs_dim, device=device) if use_rnd else None

    ep_ret, ep_len = 0.0, 0
    last_log = time.time()

    for t in range(1, steps + 1):
        a = agent.act(obs)
        obs2, r_ext, terminated, truncated, info2 = env.step(a)

        r_total = r_ext
        if rnd is not None:
            with torch.no_grad():
                r_int = rnd.intrinsic_reward(torch.tensor(obs2, dtype=torch.float32).unsqueeze(0)).item()
            r_total = r_ext + alpha * r_int

        rb.push(obs, a, r_total, obs2, terminated or truncated, info2)
        obs = obs2
        ep_ret += r_total
        ep_len += 1

        if len(rb) >= batch_size:
            batch = rb.sample(batch_size)
            _ = agent.update(batch)
            if rnd is not None and (t % rnd_update_every == 0):
                s2 = torch.tensor(batch[3], dtype=torch.float32, device=device)
                rnd.update(s2)

        if terminated or truncated:
            obs, info = env.reset()

        if time.time() - last_log > log_interval:
            print(f"[train t={t}] ep_ret={ep_ret:.2f} ep_len={ep_len} rb={len(rb)}")
            ep_ret, ep_len = 0.0, 0
            last_log = time.time()

    env.close()
