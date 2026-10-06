from __future__ import annotations

import numpy as np

CAMERA_HEIGHT_M = 0.98
FAR_M = 10.0
RGB_SIZE = 224
DEPTH_SIZE = 256


def floor_depth(size: int = DEPTH_SIZE, obstacle_m: float | None = None) -> np.ndarray:
    """Depth `(size, size)` in meters of a flat floor under a 90 degree camera, with an optional wall ahead."""
    focal = size / 2.0
    rows = np.arange(size, dtype=np.float32) + 0.5 - size / 2.0
    below = np.maximum(rows / focal, 1e-3)
    depth = np.where(rows > 0.0, np.minimum(CAMERA_HEIGHT_M / below, FAR_M), FAR_M).astype(np.float32)
    depth = np.repeat(depth[:, None], size, axis=1)
    if obstacle_m is not None:
        depth[: int(size * 0.75), int(size * 0.25) : int(size * 0.75)] = np.minimum(
            depth[: int(size * 0.75), int(size * 0.25) : int(size * 0.75)], obstacle_m
        )
    return depth


def floor_rgb(size: int = RGB_SIZE, obstacle_m: float | None = None) -> np.ndarray:
    """RGB `(size, size, 3)` uint8 of a grey floor under a blue sky, with a dark box where the wall stands."""
    rows = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    sky = np.array([0.55, 0.7, 0.9], dtype=np.float32)
    floor = np.array([0.5, 0.48, 0.45], dtype=np.float32)
    image = np.where(rows < 0.5, sky, floor * (0.6 + 0.4 * rows)) * np.ones((size, size, 3), dtype=np.float32)
    if obstacle_m is not None:
        image[: int(size * 0.75), int(size * 0.25) : int(size * 0.75)] = np.array([0.2, 0.15, 0.1])
    noise = np.random.default_rng(0).normal(0.0, 0.02, image.shape).astype(np.float32)
    return (np.clip(image + noise, 0.0, 1.0) * 255).astype(np.uint8)
