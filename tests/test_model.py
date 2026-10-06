from __future__ import annotations

import pathlib
import time

import numpy as np
import pytest
import torch
from arena_planners import weights
from arena_planners.sdk import Step

import planner
from scene import floor_depth, floor_rgb

_DIR = pathlib.Path(planner.__file__).parent
_STEPS = 5


def _load(variant: str) -> planner.Navdp:
    missing = weights.missing(_DIR)
    if missing:
        pytest.skip(f"weights {missing} missing, run `arena feature planners add navdp`")
    if not torch.cuda.is_available():
        pytest.skip("the real-weight test needs a CUDA device")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    nav = planner.build({"variant": variant, "device": "cuda"})
    allocated = torch.cuda.memory_allocated() / 2**30
    print(f"\n{variant} load {time.perf_counter() - start:.1f} s, {allocated:.2f} GiB allocated")
    return nav


@pytest.fixture(scope="module")
def navdp() -> planner.Navdp:
    return _load("navdp")


@pytest.fixture(scope="module")
def xnavdp() -> planner.Navdp:
    return _load("x-navdp")


def _chunk(result: Step) -> np.ndarray:
    assert isinstance(result, Step)
    chunk = np.asarray(result.chunk)
    assert chunk.shape == (24, 2)
    assert np.isfinite(chunk).all()
    return chunk


def _timed(nav: planner.Navdp, features: dict, label: str) -> np.ndarray:
    latencies = []
    chunk = None
    for i in range(_STEPS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        chunk = _chunk(nav.step({**features, "robot_pose": np.array([0.2 * i, 0.0, 0.0])}))
        torch.cuda.synchronize()
        latencies.append(1000 * (time.perf_counter() - start))
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{label}: first step {latencies[0]:.0f} ms, then {np.mean(latencies[1:]):.0f} ms mean, peak {peak:.2f} GiB")
    assert chunk is not None
    return chunk


def _progress(chunk: np.ndarray) -> None:
    steps = np.linalg.norm(np.diff(np.vstack([np.zeros(2), chunk]), axis=0), axis=1)
    assert chunk[-1, 0] > 0.3
    assert steps.max() < 0.5


@pytest.mark.parametrize(("side", "goal_y"), [("left", 2.0), ("right", -2.0)])
def test_navdp_goal_side_decides_the_turn_on_an_open_floor(navdp: planner.Navdp, side: str, goal_y: float):
    planner._planner = navdp
    navdp.reset({"goal_pose": {"x": 4.0, "y": goal_y, "theta": 0.0}})
    chunk = _timed(navdp, {"rgb": floor_rgb(), "depth": floor_depth()}, f"navdp {side}")
    np.set_printoptions(precision=3, suppress=True)
    print(f"navdp {side} chunk (m):\n{chunk}")
    _progress(chunk)
    assert np.sign(chunk[-1, 1]) == np.sign(goal_y)


def test_navdp_critic_prefers_the_open_floor(navdp: planner.Navdp):
    policy = navdp.policy
    assert isinstance(policy, planner.NavdpPolicy)
    values = {}
    for name, wall in (("open", None), ("blocked", 0.6)):
        navdp.reset({"goal_pose": {"x": 4.0, "y": 0.0, "theta": 0.0}})
        images = policy.memory.push(planner.process_image(floor_rgb(obstacle_m=wall)))
        depths = planner.process_depth(floor_depth(obstacle_m=wall))[np.newaxis]
        goals = planner.clip_goal_navdp(np.array([4.0, 0.0, 0.0]))[np.newaxis]
        _, critic, _, _ = policy.network.predict_pointgoal_action(goals, images, depths, sample_num=16)
        values[name] = float(critic.max())
    print(f"navdp critic max open {values['open']:.2f}, blocked {values['blocked']:.2f}")
    assert values["open"] > values["blocked"]


def test_navdp_replays_an_episode(navdp: planner.Navdp):
    features = {"rgb": floor_rgb(), "depth": floor_depth(), "robot_pose": np.zeros(3)}
    navdp.reset({"goal_pose": {"x": 4.0, "y": 0.0, "theta": 0.0}})
    first = _chunk(navdp.step(features))
    navdp.reset({"goal_pose": {"x": 4.0, "y": 0.0, "theta": 0.0}})
    np.testing.assert_array_equal(_chunk(navdp.step(features)), first)


@pytest.mark.parametrize(("side", "goal_y"), [("left", 2.0), ("right", -2.0)])
def test_xnavdp_goal_side_decides_the_turn_on_an_open_floor(xnavdp: planner.Navdp, side: str, goal_y: float):
    xnavdp.reset({"goal_pose": {"x": 4.0, "y": goal_y, "theta": 0.0}})
    chunk = _timed(xnavdp, {"rgb": floor_rgb(), "depth": floor_depth()}, f"x-navdp {side}")
    np.set_printoptions(precision=3, suppress=True)
    print(f"x-navdp {side} chunk (m):\n{chunk}")
    _progress(chunk)
    assert np.sign(chunk[-1, 1]) == np.sign(goal_y)
    assert xnavdp.policy.guidance.valid


def test_xnavdp_guidance_runs_with_a_committed_trajectory(xnavdp: planner.Navdp):
    xnavdp.reset({"goal_pose": {"x": 4.0, "y": 0.0, "theta": 0.0}})
    features = {"rgb": floor_rgb(), "depth": floor_depth()}
    for i in range(5):
        _chunk(xnavdp.step({**features, "robot_pose": np.array([0.1 * i, 0.0, 0.0])}))
    guidance = xnavdp.policy.guidance
    prev_action, segment_len = guidance.previous_action(np.array([0.5, 0.0, 0.0]), planner.yaw_quaternion(0.0))
    assert int(segment_len[0]) > 0
    assert torch.isfinite(prev_action).all()


def test_navdp_turns_in_place_toward_a_subgoal_behind(navdp: planner.Navdp):
    navdp.reset({"goal_pose": {"x": 8.0, "y": 0.0, "theta": 0.0}})
    features = {"rgb": floor_rgb(), "depth": floor_depth(), "robot_pose": np.zeros(3)}
    behind_left = np.array([-3.0, 1.0, 0.0], dtype=np.float32)
    assert navdp.step({**features, "subgoal": behind_left}) == Step(chunk=[[-0.5, 0.5]])
    _progress(_chunk(navdp.step(features)))


def test_xnavdp_predicts_toward_a_goal_behind(xnavdp: planner.Navdp):
    xnavdp.reset({"goal_pose": {"x": -4.0, "y": 1.0, "theta": 0.0}})
    _chunk(xnavdp.step({"rgb": floor_rgb(), "depth": floor_depth(), "robot_pose": np.zeros(3)}))
