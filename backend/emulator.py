# backend/emulator.py
from __future__ import annotations
from typing import Optional
from pyboy import PyBoy

def make_pyboy(rom_path: str, scale: int = 2, window: str = "SDL2") -> PyBoy:
    pb = PyBoy(rom_path, window=window, scale=scale)
    return pb

def close_pyboy(pyboy: Optional[PyBoy]) -> None:
    if pyboy is not None:
        try:
            pyboy.stop()
        except Exception:
            pass