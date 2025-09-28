# config/__init__.py
from __future__ import annotations
import os
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

ROM_PATH: Optional[str] = os.getenv("ROM_PATH")
SEED: int = int(os.getenv("SEED", "42"))

def validate_config() -> None:
    if not ROM_PATH or not os.path.exists(ROM_PATH):
        raise FileNotFoundError(f"ROM_PATH inválido: {ROM_PATH}")