from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
from arena_planners.bridge.chunk import check_chunk
from arena_planners.sdk import Step

import planner
from navdp_model.policy_network import NavDP_Policy
from navdp_model.policy_network_embodiment import NavDP_Policy_Embodiment

_CPU = torch.device("cpu")
_GOAL = {"goal_pose": {"x": 4.0, "y": 1.0, "theta": 0.0}}


def _save(network: torch.nn.Module, path: pathlib.Path) -> pathlib.Path:
    torch.save(network.state_dict(), path)
    return path


@pytest.fixture(scope="module")
def navdp_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    torch.manual_seed(0)
    network = NavDP_Policy(temporal_depth=2, device=_CPU)
    return _save(network, tmp_path_factory.mktemp("navdp") / "navdp_pretrain.ckpt")


@pytest.fixture(scope="module")
def xnavdp_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    torch.manual_seed(0)
    network = NavDP_Policy_Embodiment(temporal_depth=2, device=_CPU)
    return _save(network, tmp_path_factory.mktemp("xnavdp") / "x-navdp_posttrain.ckpt")


def _navdp(checkpoint: pathlib.Path, stop_threshold: float = -3.0) -> planner.Navdp:
    policy = planner.NavdpPolicy(_CPU, stop_threshold, checkpoint=checkpoint, temporal_depth=2)
    return planner.Navdp(policy, seed=0, flip_pause_s=1.5)


def _xnavdp(checkpoint: pathlib.Path) -> planner.Navdp:
    policy = planner.XNavdpPolicy(_CPU, 0, 0, checkpoint=checkpoint, temporal_depth=2)
    return planner.Navdp(policy, seed=0, flip_pause_s=1.5)


def _chunk(result: Step) -> np.ndarray:
    assert isinstance(result, Step)
    assert not result.action and not result.command and not result.signal
    chunk = np.asarray(result.chunk)
    assert chunk.shape == (24, 2)
    assert np.isfinite(chunk).all()
    assert check_chunk("waypoints", result.chunk) == result.chunk
    return chunk


def test_missing_tensors_fail_the_load(navdp_checkpoint: pathlib.Path, tmp_path: pathlib.Path):
    state = torch.load(navdp_checkpoint, weights_only=True)
    del state["point_encoder.weight"]
    torch.save(state, tmp_path / "short.ckpt")
    with pytest.raises(ValueError, match="lacks 1 tensors"):
        planner._load_into(NavDP_Policy(temporal_depth=2, device=_CPU), tmp_path / "short.ckpt")


def test_missing_checkpoint_names_the_fetch_command(tmp_path: pathlib.Path):
    with pytest.raises(FileNotFoundError, match="arena feature planners add navdp"):
        planner._load_state(tmp_path / "none.ckpt")


def test_navdp_step_returns_24_waypoints(navdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _navdp(navdp_checkpoint)
    nav.reset(_GOAL)
    _chunk(nav.step(open_scene))
    assert len(nav.policy.memory.frames) == 1


def test_navdp_replays_after_reset(navdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _navdp(navdp_checkpoint)
    nav.reset(_GOAL)
    first = _chunk(nav.step(open_scene))
    nav.reset(_GOAL)
    np.testing.assert_array_equal(_chunk(nav.step(open_scene)), first)


def test_navdp_turns_when_no_candidate_passes_the_critic(navdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _navdp(navdp_checkpoint, stop_threshold=1e9)
    nav.reset(_GOAL)
    chunk = _chunk(nav.step(open_scene))
    assert chunk[:, 0].max() == 0.0
    assert np.abs(chunk[:, 1]).min() == 1.0


def test_holds_still_without_goal_or_inputs(navdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _navdp(navdp_checkpoint)
    nav.reset(None)
    assert nav.step(open_scene) == Step()
    nav.reset(_GOAL)
    assert nav.step({**open_scene, "robot_pose": None}) == Step()
    assert nav.step({**open_scene, "rgb": np.zeros((0,), dtype=np.uint8)}) == Step()
    assert nav.step({**open_scene, "depth": None}) == Step()


def test_xnavdp_step_commits_the_trajectory_for_guidance(xnavdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _xnavdp(xnavdp_checkpoint)
    nav.reset(_GOAL)
    guidance = nav.policy.guidance
    for i in range(4):
        chunk = _chunk(nav.step({**open_scene, "robot_pose": np.array([0.3 * i, 0.0, 0.0])}))
        assert guidance.step_count == i + 1
    assert guidance.valid
    np.testing.assert_allclose(guidance.last_trajectory[1:, :2], chunk)
    prev_action, segment_len = guidance.previous_action(np.array([1.0, 0.0, 0.0]), planner.yaw_quaternion(0.0))
    assert prev_action.shape == (1, 24, 3)
    assert 0 < int(segment_len[0]) <= 24
    assert torch.isfinite(prev_action).all()


def test_xnavdp_stuck_detection_needs_five_still_poses(xnavdp_checkpoint: pathlib.Path):
    guidance = planner.Guidance(NavDP_Policy_Embodiment(temporal_depth=2, device=_CPU), _CPU)
    for _ in range(4):
        guidance.update_stuck(np.zeros(3))
        assert not guidance.stuck
    guidance.update_stuck(np.array([0.1, 0.0, 0.0]))
    assert guidance.stuck
    assert guidance.guidance_factor().max() == 0.0
    guidance.update_stuck(np.array([2.0, 0.0, 0.0]))
    assert not guidance.stuck
    np.testing.assert_allclose(guidance.guidance_factor()[0], [0.5] * 6 + [0.05] * 2)


def test_xnavdp_pause_re_emits_the_committed_chunk(xnavdp_checkpoint: pathlib.Path, open_scene: dict):
    nav = _xnavdp(xnavdp_checkpoint)
    nav.reset(_GOAL)
    first = _chunk(nav.step(open_scene))
    nav.pause_until = float("inf")
    moved = np.array([0.5, 0.2, 0.3])
    held = _chunk(nav.step({**open_scene, "robot_pose": moved}))
    expected = planner.map_to_robot(moved, nav.held)
    np.testing.assert_allclose(held, expected, atol=1e-9)
    assert not np.allclose(held, first)
    assert nav.policy.guidance.step_count == 1
