# src/envs/overworld_env.py
from __future__ import annotations
import os
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from dotenv import load_dotenv
from pyboy import PyBoy

from backend.emulator import make_pyboy, close_pyboy

# Cargar .env directamente aquí
load_dotenv()
ROM_PATH = os.getenv("ROM_PATH")
SEED = int(os.getenv("SEED", "42"))

# Direcciones RAM (placeholder)
MAP_ID_ADDR = 0xD35E
X_ADDR = 0xD361
Y_ADDR = 0xD362

ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT", "A", "B", "START", "SELECT", "WAIT"]

class OverworldEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, render_mode: Optional[str] = None, max_no_progress: int = 120):
        super().__init__()
        self.render_mode = render_mode
        self.max_no_progress = max_no_progress
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        self.pyboy: Optional[PyBoy] = None
        self.prev_xy: Optional[np.ndarray] = None
        self.no_progress: int = 0
        # RND mínimo
        rng = np.random.RandomState(SEED)
        self._rnd_W = rng.randn(3, 16).astype(np.float32)

    def _validate_rom_path(self) -> str:
        if not ROM_PATH or not os.path.exists(ROM_PATH):
            raise FileNotFoundError(f"ROM_PATH inválido: {ROM_PATH}")
        return ROM_PATH

    def _obs(self) -> np.ndarray:
        if self.pyboy is None:
            raise RuntimeError("PyBoy no inicializado")
        mem = self.pyboy.memory
        map_id = mem[MAP_ID_ADDR] & 0xFF
        x = mem[X_ADDR] & 0xFF
        y = mem[Y_ADDR] & 0xFF
        return np.array([map_id/255.0, x/255.0, y/255.0], dtype=np.float32)

    def _intrinsic_reward(self, obs: np.ndarray) -> float:
        z_tgt = obs @ self._rnd_W
        # Predictor nulo para cableado base
        err = float(np.mean(z_tgt * z_tgt))
        return err

    def _press_and_tick(self, button: str, frames: int = 2) -> None:
        if self.pyboy is None:
            raise RuntimeError("PyBoy no inicializado")
        # API documentada: button_press / tick / button_release
        self.pyboy.button_press(button)
        for _ in range(frames):
            self.pyboy.tick()
        self.pyboy.button_release(button)
        self.pyboy.tick()

    def _apply_action(self, a_idx: int) -> None:
        if self.pyboy is None:
            raise RuntimeError("PyBoy no inicializado")
        
        act = ACTIONS[a_idx]
        if act == "WAIT":
            self.pyboy.tick()
            return
        
        # mapear a strings compatibles con PyBoy.button_press
        mapping = {
            "UP": "up", "DOWN": "down", "LEFT": "left", "RIGHT": "right",
            "A": "a", "B": "b", "START": "start", "SELECT": "select"
        }
        self._press_and_tick(mapping[act], frames=2)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        rom_path = self._validate_rom_path()
        
        if self.pyboy is not None:
            close_pyboy(self.pyboy)
        
        # Crear y estabilizar
        self.pyboy = make_pyboy(rom_path, scale=2, window="SDL2")
        for _ in range(30):
            self.pyboy.tick()
        
        obs = self._obs()
        self.prev_xy = obs[1:].copy()
        self.no_progress = 0
        return obs, {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._apply_action(action)
        obs = self._obs()
        xy = obs[1:]
        
        moved = False
        if self.prev_xy is not None:
            moved = bool(np.any(np.abs(xy - self.prev_xy) > (1.0/255.0)))
        
        self.no_progress = 0 if moved else (self.no_progress + 1)
        self.prev_xy = xy.copy()

        r_int = self._intrinsic_reward(obs)
        stuck = self.no_progress >= self.max_no_progress
        reward = r_int - (0.01 if stuck else 0.0)

        terminated = False
        truncated = False
        info: Dict[str, Any] = {"r_int": r_int, "stuck": stuck}
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if self.pyboy is not None:
            close_pyboy(self.pyboy)
            self.pyboy = None