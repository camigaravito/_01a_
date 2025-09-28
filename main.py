# main.py
from src.envs.overworld_env import OverworldEnv
from src.replay_buffer import ReplayBuffer

def run_smoke_test(steps=200):
    env = OverworldEnv(render_mode="human", max_no_progress=180)
    rb = ReplayBuffer(capacity=5000)
    obs, info = env.reset(seed=123)
    for t in range(steps):
        a = env.action_space.sample()
        obs2, r, terminated, truncated, info2 = env.step(a)
        rb.push(obs, a, r, obs2, terminated or truncated, info2)
        obs = obs2
        if terminated or truncated:
            obs, info = env.reset()
        if (t + 1) % 50 == 0:
            print(f"[t={t+1}] r={r:.4f} | stuck={info2.get('stuck')} | rb={len(rb)}")
    env.close()

if __name__ == "__main__":
    run_smoke_test()