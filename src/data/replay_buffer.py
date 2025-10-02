# src/data/replay_buffer.py
from collections import deque
import numpy as np
from typing import Deque, Tuple, Any, List

class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool, Any]] = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done, info=None):
        self.buf.append((np.array(s, dtype=np.float32),
                         int(a),
                         float(r),
                         np.array(s2, dtype=np.float32),
                         bool(done),
                         info or {}))

    def sample(self, batch_size: int):
        idx = np.random.choice(len(self.buf), size=batch_size, replace=False)
        batch = [self.buf[i] for i in idx]
        s, a, r, s2, d, info = zip(*batch)
        return np.stack(s), np.array(a), np.array(r, dtype=np.float32), np.stack(s2), np.array(d), info

    def __len__(self):
        return len(self.buf)
