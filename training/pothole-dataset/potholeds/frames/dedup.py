"""Near-duplicate frame detection with a difference hash on numpy arrays (pure; no cv2/PIL)."""
from __future__ import annotations

import numpy as np


def area_resize(gray: np.ndarray, w: int, h: int) -> np.ndarray:
    """Box-filter downscale of a 2-D array to (h, w) using an integral image."""
    a = np.asarray(gray, dtype=np.float64)
    H, W = a.shape[:2]
    ii = np.zeros((H + 1, W + 1))
    ii[1:, 1:] = a.cumsum(0).cumsum(1)
    ys = np.linspace(0, H, h + 1).round().astype(int)
    xs = np.linspace(0, W, w + 1).round().astype(int)
    ys[1:] = np.maximum(ys[1:], ys[:-1] + 1)
    xs[1:] = np.maximum(xs[1:], xs[:-1] + 1)
    ys, xs = np.minimum(ys, H), np.minimum(xs, W)
    s = ii[ys[1:]][:, xs[1:]] - ii[ys[:-1]][:, xs[1:]] - ii[ys[1:]][:, xs[:-1]] + ii[ys[:-1]][:, xs[:-1]]
    area = np.outer(np.maximum(ys[1:] - ys[:-1], 1), np.maximum(xs[1:] - xs[:-1], 1))
    return s / area


def to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim == 3:
        a = a[..., :3].astype(np.float64) @ np.array([0.114, 0.587, 0.299])  # BGR (cv2) weights
    return a


def dhash(img: np.ndarray, size: int = 16, road_from: float = 0.40) -> np.ndarray:
    """256-bit difference hash of the road part of the frame (rows below road_from * H), as bool array.
    The OSD text rows (clock) are excluded so a parked vehicle gives identical hashes."""
    g = to_gray(img)
    g = g[int(road_from * g.shape[0]):]
    s = area_resize(g, size + 1, size)
    return (s[:, 1:] > s[:, :-1]).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(np.asarray(a) != np.asarray(b)))


class Deduper:
    """Keeps a frame unless its hash is within max_dist of one of the last `memory` kept frames."""

    def __init__(self, max_dist: int = 24, memory: int = 3):
        self.max_dist, self.memory = max_dist, memory
        self.kept: list[np.ndarray] = []

    def check(self, h: np.ndarray) -> tuple[bool, int]:
        d = min((hamming(h, k) for k in self.kept[-self.memory:]), default=10**6)
        if d <= self.max_dist:
            return False, d
        self.kept.append(h)
        return True, d

    def reset(self) -> None:
        self.kept.clear()
