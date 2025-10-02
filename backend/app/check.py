# src/app/check.py
from stable_baselines3.common.env_checker import check_env  # type: ignore
from src.envs.overworld_env import OverworldEnv

def validate_env(seed: int = 123, max_no_progress: int = 120):
    env = OverworldEnv(render_mode=None, max_no_progress=max_no_progress)
    check_env(env, warn=True)
    env.reset(seed=seed)
    for _ in range(5):
        env.step(env.action_space.sample())
    env.close()
