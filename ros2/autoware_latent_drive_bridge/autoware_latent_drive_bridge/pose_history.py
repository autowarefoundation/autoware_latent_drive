"""The ego poses of the last seconds, by stamp, for placing a frame's plan where the ego was at that frame."""

from __future__ import annotations

from collections import deque
from typing import Optional

JUMP_BACK_S = 1.0  # latentdrive_node drops its odometry history on the same jump (a looping bag, a new run)


class PoseHistory:
    """(stamp_s, x, y, yaw, z) of the last `maxlen` odometry messages; forgotten when the clock goes back."""

    def __init__(self, maxlen: int = 400) -> None:  # ~8 s at 50 Hz
        self._poses: deque = deque(maxlen=maxlen)

    def __len__(self) -> int:
        return len(self._poses)

    def add(self, stamp_s: float, x: float, y: float, yaw: float, z: float = 0.0) -> bool:
        """Adds a pose; returns True when the clock went back and the older poses were dropped."""
        jumped = bool(self._poses) and stamp_s < self._poses[-1][0] - JUMP_BACK_S
        if jumped:
            self._poses.clear()
        self._poses.append((stamp_s, x, y, yaw, z))
        return jumped

    def at(self, stamp_s: float, max_gap_s: float) -> Optional[tuple]:
        """The pose stamped nearest stamp_s, or None if none lies within max_gap_s."""
        if not self._poses:
            return None
        best = min(self._poses, key=lambda p: abs(p[0] - stamp_s))
        return best if abs(best[0] - stamp_s) <= max_gap_s else None

    def latest(self) -> Optional[tuple]:
        return self._poses[-1] if self._poses else None
