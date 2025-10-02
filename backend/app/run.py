# src/app/run.py
from __future__ import annotations
from src.envs.overworld_env import OverworldEnv
from src.data.replay_buffer import ReplayBuffer

def smoke_test(steps: int = 300, seed: int = 123, max_no_progress: int = 180, render: bool = True):
    env = OverworldEnv(render_mode="human" if render else None, max_no_progress=max_no_progress)
    rb = ReplayBuffer(capacity=10_000)
    obs, info = env.reset(seed=seed)
    for t in range(steps):
        a = env.action_space.sample()
        obs2, r, terminated, truncated, info2 = env.step(a)
        rb.push(obs, a, r, obs2, terminated or truncated, info2)
        obs = obs2
        if terminated or truncated:
            obs, info = env.reset()
    env.close()
