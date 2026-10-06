from __future__ import annotations

import numpy as np
import pytest

from scene import floor_depth, floor_rgb


@pytest.fixture
def open_scene() -> dict:
    return {"rgb": floor_rgb(), "depth": floor_depth(), "robot_pose": np.zeros(3)}


@pytest.fixture
def blocked_scene() -> dict:
    return {"rgb": floor_rgb(obstacle_m=0.6), "depth": floor_depth(obstacle_m=0.6), "robot_pose": np.zeros(3)}
