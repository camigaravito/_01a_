# tests/test_env.py
from stable_baselines3.common.env_checker import check_env  # type: ignore
from src.envs.overworld_env import OverworldEnv

def test_overworld_env_check():
    env = OverworldEnv(render_mode=None, max_no_progress=60)
    check_env(env, warn=True)
    obs, info = env.reset(seed=123)
    for _ in range(5):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
    env.close()
