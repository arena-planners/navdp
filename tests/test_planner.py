from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
import yaml
from arena_planners import goal, weights
from arena_planners.bridge.chunk import check_chunk, chunk_config_from_manifest, robot_to_map

import planner

_PLANNER_DIR = pathlib.Path(planner.__file__).parent


def _manifest() -> dict:
    with open(_PLANNER_DIR / "planner.yaml") as fh:
        return yaml.safe_load(fh)


def test_goal_in_robot_frame_rotates_by_heading():
    encoded = planner.goal_in_robot_frame(np.array([1.0, 1.0, math.pi / 2]), {"x": 1.0, "y": 3.0, "theta": 0.0})
    np.testing.assert_allclose(encoded, [2.0, 0.0, 0.0], atol=1e-6)


def test_goal_in_robot_frame_left_is_positive_y():
    encoded = planner.goal_in_robot_frame(np.zeros(3), {"x": 0.0, "y": 2.0, "theta": 1.0})
    np.testing.assert_allclose(encoded, [0.0, 2.0, 0.0], atol=1e-6)
    assert encoded.dtype == np.float32


def test_navdp_clip_drops_goals_behind_the_robot():
    np.testing.assert_allclose(planner.clip_goal_navdp(np.array([-3.0, 12.0, 0.0])), [0.0, 10.0, 0.0])
    np.testing.assert_allclose(planner.clip_goal_navdp(np.array([4.0, -2.0, 0.0])), [4.0, -2.0, 0.0])


def test_xnavdp_clip_keeps_the_goal_direction():
    clipped = planner.clip_goal_xnavdp(np.array([30.0, -40.0, 0.0]))
    np.testing.assert_allclose(clipped, [15.0, -20.0, 0.0], atol=1e-4)
    np.testing.assert_allclose(planner.clip_goal_xnavdp(np.array([-3.0, 4.0, 0.0])), [-3.0, 4.0, 0.0])


def test_process_image_letterboxes_a_wide_frame():
    frame = np.full((360, 640, 3), 200, dtype=np.uint8)
    out = planner.process_image(frame)
    assert out.shape == (224, 224, 3)
    assert out.dtype == np.float32
    assert out[:40].max() == 0.0 and out[-40:].max() == 0.0
    np.testing.assert_allclose(out[112], 200 / 255, atol=1e-6)


def test_process_image_keeps_a_square_frame_and_drops_alpha():
    frame = np.full((224, 224, 4), 100, dtype=np.uint8)
    out = planner.process_image(frame)
    assert out.shape == (224, 224, 3)
    np.testing.assert_allclose(out, 100 / 255, atol=1e-6)


def test_process_depth_clips_range_and_non_returns():
    depth = np.full((256, 256), 2.0, dtype=np.float32)
    depth[:40] = np.nan
    depth[40:80] = np.inf
    depth[80:120] = 7.0
    depth[120:160] = 0.05
    out = planner.process_depth(depth)
    assert out.shape == (224, 224, 1)
    assert out[:100].max() == 0.0
    np.testing.assert_allclose(out[200], 2.0, atol=1e-6)


def test_process_depth_reads_millimeters():
    out = planner.process_depth(np.full((256, 256), 1500, dtype=np.uint16))
    np.testing.assert_allclose(out, 1.5, atol=1e-6)


def test_frame_queue_pads_the_front_until_eight_frames():
    queue = planner.FrameQueue()
    frames = [np.full((224, 224, 3), i + 1, dtype=np.float32) for i in range(10)]
    first = queue.push(frames[0])
    assert first.shape == (1, 8, 224, 224, 3)
    assert first[0, :7].max() == 0.0 and first[0, 7, 0, 0, 0] == 1.0
    for frame in frames[1:]:
        last = queue.push(frame)
    np.testing.assert_array_equal(last[0, :, 0, 0, 0], np.arange(3, 11))


def test_frame_history_samples_seven_past_frames_plus_current():
    history = planner.FrameHistory()
    for i in range(16):
        history.push(np.full((224, 224, 3), i + 1, dtype=np.float32))
    sampled = history.push(np.full((224, 224, 3), 99, dtype=np.float32))
    assert sampled.shape == (1, 8, 224, 224, 3)
    np.testing.assert_array_equal(sampled[0, :, 0, 0, 0], [1, 3, 6, 8, 11, 13, 16, 99])


def test_chunk_is_xy_in_meters():
    trajectory = np.zeros((24, 3))
    trajectory[:, 0] = np.linspace(0.1, 2.4, 24)
    trajectory[:, 1] = -0.5
    trajectory[:, 2] = 7.0
    chunk = planner.to_chunk(trajectory)
    assert len(chunk) == 24 and all(len(point) == 2 for point in chunk)
    np.testing.assert_allclose(chunk[-1], [2.4, -0.5])
    assert check_chunk("waypoints", chunk) == chunk


def test_map_to_robot_inverts_robot_to_map():
    pose = np.array([2.0, -1.0, 0.7])
    points = [[1.0, 0.5], [2.0, -0.25]]
    back = planner.map_to_robot(pose, robot_to_map(pose, points))
    np.testing.assert_allclose(back, points, atol=1e-9)


def test_yaw_quaternion_matches_scipy():
    from scipy.spatial.transform import Rotation

    quat = planner.yaw_quaternion(0.9)
    np.testing.assert_allclose(Rotation.from_quat(quat).as_euler("xyz")[2], 0.9, atol=1e-9)


@pytest.mark.parametrize(
    ("name", "checkpoint", "samples"), [("navdp", "navdp_pretrain.ckpt", 16), ("x-navdp", "x-navdp_posttrain.ckpt", 8)]
)
def test_variant_from_config(name: str, checkpoint: str, samples: int):
    variant = planner.variant_from_config({"variant": name})
    assert variant.checkpoint == checkpoint and variant.sample_num == samples


def test_unknown_variant_and_embodiment_are_refused():
    with pytest.raises(ValueError, match="variant"):
        planner.variant_from_config({"variant": "navdp-v2"})
    with pytest.raises(ValueError, match="embodiment"):
        planner.embodiment_from_config({"embodiment": "drone"})
    assert planner.embodiment_from_config({}) == 0
    assert planner.embodiment_from_config({"embodiment": "quadruped"}) == 2


def test_manifest_is_a_chunked_point_goal_planner():
    manifest = _manifest()
    assert manifest["action_type"] == "waypoints"
    assert goal.declared(manifest) == frozenset({"pose"})
    config = chunk_config_from_manifest(manifest)
    assert config.execute_s == pytest.approx(1.0 / manifest["rate_hz"], abs=1e-3)
    assert config.speed_mps == pytest.approx(0.5)
    sources = manifest["observations"]["datasources"]
    assert sources["rgb"]["params"]["sensor"] == "image"
    assert sources["depth"]["params"]["sensor"] == "depth"
    assert set(manifest["config"]) == {"variant", "device", "seed", "stop_threshold", "embodiment", "flip_pause_s"}


def test_weights_manifest_pins_both_checkpoints():
    entries = weights.read(_PLANNER_DIR)
    assert {pathlib.PurePosixPath(entry.dest).name for entry in entries} == {
        variant.checkpoint for variant in planner.VARIANTS.values()
    }
    assert {entry.repo for entry in entries} == {"InternRobotics/X-NavDP"}
    assert {entry.revision for entry in entries} == {"7cee38a8d8308874d2b8488783c612f42060ac41"}
    assert all(pathlib.PurePosixPath(entry.dest).parent == pathlib.PurePosixPath("model") for entry in entries)


def test_steering_goal_prefers_the_plan_subgoal():
    goal_pose = {"x": 9.0, "y": 0.0, "theta": 0.0}
    assert planner.steering_goal({}, goal_pose) == goal_pose
    assert planner.steering_goal({"subgoal": None}, goal_pose) == goal_pose
    subgoal = np.array([1.0, 2.0, 0.5], dtype=np.float32)
    assert planner.steering_goal({"subgoal": subgoal}, goal_pose) == {"x": 1.0, "y": 2.0, "theta": 0.5}


def test_manifest_steers_by_the_global_plan_subgoal():
    manifest = _manifest()
    assert manifest["depends"]["global_plan"] is True
    with pytest.raises(ValueError):
        goal.withhold_pose(manifest)
    sources = manifest["observations"]["datasources"]
    assert sources["subgoal"] == {"type": "SubgoalGenerator", "params": {"lookahead": 6.0}}
    assert sources["robot_pose_from_tf"]["type"] == "RobotPoseTFGenerator"
    assert sources["goal_pose"] == {"type": "geometry_msgs/PoseStamped", "params": {"topic": "goal_pose"}}
    assert sources["global_plan"] == {"type": "nav_msgs/Path", "params": {"topic": "plan"}}
    assert sources["costmap"] == {"type": "nav_msgs/OccupancyGrid", "params": {"topic": "global_costmap/costmap"}}
    names = list(sources)
    assert names.index("robot_pose_from_tf") < names.index("subgoal")


def test_turn_toward_points_behind_on_the_goal_side():
    assert planner.turn_toward(np.array([-3.0, 1.0, 0.0])) == [[-0.5, 0.5]]
    assert planner.turn_toward(np.array([-3.0, -1.0, 0.0])) == [[-0.5, -0.5]]
