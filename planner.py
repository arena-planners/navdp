"""NavDP and X-NavDP point-goal wrapper for the arena_planners bridge."""

from __future__ import annotations

import collections
import dataclasses
import logging
import math
import pathlib
import time

import cv2
import numpy as np
import torch
from arena_planners.bridge.chunk import robot_to_map
from arena_planners.sdk import Step, load_manifest, main_loop
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

from navdp_model.policy_network import NavDP_Policy
from navdp_model.policy_network_embodiment import NavDP_Policy_Embodiment

_DIR = pathlib.Path(__file__).parent
_MODEL = _DIR / "model"
_FETCH_HINT = "run `arena feature planners add navdp` (or `python -m arena_planners fetch navdp`)"

IMAGE_SIZE = 224
MEMORY_SIZE = 8
PREDICT_SIZE = 24
_TEMPORAL_DEPTH = 16
_HEADS = 8
_TOKEN_DIM = 384

DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 5.0
_DEPTH_MM_PER_M = 1000.0

NAVDP_GOAL_CLIP_M = 10.0
XNAVDP_GOAL_CLIP_M = 25.0
TURN_POINT_M = 0.5

_HISTORY_WINDOW = 16
_STUCK_WINDOW = 5
_STUCK_XY_THRESHOLD_M = 0.25
_GUIDANCE_STEP = 5
_GUIDANCE_FACTORS = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.05, 0.05], dtype=np.float32)
_GUIDANCE_WARMUP_STEPS = 3
_DENSER_RATIO = 50
_ON_PATH_M = 0.02
_SMOOTH_FACTOR = 0.5
_VELOCITY_SCALE = 4.0

EMBODIMENTS: dict[str, int] = {"wheeled": 0, "humanoid": 1, "quadruped": 2}

_log = logging.getLogger("navdp")


@dataclasses.dataclass(frozen=True)
class Variant:
    """One released checkpoint and the inference recipe of its upstream server."""

    name: str
    checkpoint: str
    sample_num: int


VARIANTS: dict[str, Variant] = {
    "navdp": Variant(name="navdp", checkpoint="navdp_pretrain.ckpt", sample_num=16),
    "x-navdp": Variant(name="x-navdp", checkpoint="x-navdp_posttrain.ckpt", sample_num=8),
}


def variant_from_config(config: dict) -> Variant:
    name = str(config.get("variant", "navdp"))
    if name not in VARIANTS:
        raise ValueError(f"navdp: variant {name!r} unknown, expected one of {sorted(VARIANTS)}")
    return VARIANTS[name]


def embodiment_from_config(config: dict) -> int:
    name = str(config.get("embodiment", "wheeled"))
    if name not in EMBODIMENTS:
        raise ValueError(f"navdp: embodiment {name!r} unknown, expected one of {sorted(EMBODIMENTS)}")
    return EMBODIMENTS[name]


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _letterbox(image: np.ndarray, pad_value: float) -> np.ndarray:
    """Upstream's resize to 224 on the long side, symmetric constant pad, and resize to 224x224."""
    height, width = image.shape[:2]
    prop = IMAGE_SIZE / max(height, width)
    resized = cv2.resize(image, (-1, -1), fx=prop, fy=prop)
    pad_width = max((IMAGE_SIZE - resized.shape[1]) // 2, 0)
    pad_height = max((IMAGE_SIZE - resized.shape[0]) // 2, 0)
    pads = ((pad_height, pad_height), (pad_width, pad_width)) + ((0, 0),) * (resized.ndim - 2)
    padded = np.pad(resized, pads, mode="constant", constant_values=pad_value)
    return cv2.resize(padded, (IMAGE_SIZE, IMAGE_SIZE))


def process_image(image: np.ndarray) -> np.ndarray:
    """Model RGB frame `(224, 224, 3)` float32 in [0, 1] from an `(H, W, 3)` or `(H, W, 4)` uint8 frame."""
    rgb = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
    return _letterbox(rgb, 0).astype(np.float32) / 255.0


def process_depth(depth: np.ndarray) -> np.ndarray:
    """Model depth `(224, 224, 1)` float32 in meters, non-returns and anything outside [0.1, 5] m set to 0."""
    arr = np.asarray(depth)
    meters = arr.astype(np.float32) / _DEPTH_MM_PER_M if arr.dtype == np.uint16 else arr.astype(np.float32)
    meters = np.nan_to_num(meters.reshape(meters.shape[:2]), nan=0.0, posinf=0.0, neginf=0.0)
    resized = _letterbox(meters, 0.0)
    resized[resized > DEPTH_MAX_M] = 0.0
    resized[resized < DEPTH_MIN_M] = 0.0
    return resized[:, :, np.newaxis]


def goal_in_robot_frame(robot: np.ndarray, goal: dict) -> np.ndarray:
    """Point goal `[fwd, left, 0]` in meters in the robot frame, the upstream server's goal vector."""
    rx, ry, rtheta = (float(v) for v in robot[:3])
    dx, dy = goal["x"] - rx, goal["y"] - ry
    fwd = dx * math.cos(rtheta) + dy * math.sin(rtheta)
    left = -dx * math.sin(rtheta) + dy * math.cos(rtheta)
    return np.array([fwd, left, 0.0], dtype=np.float32)


def steering_goal(features: dict, goal: dict) -> dict:
    """The global plan's lookahead point when the bridge sends one as `subgoal`, else the episode goal."""
    subgoal = features.get("subgoal")
    if subgoal is None:
        return goal
    x, y, theta = (float(v) for v in np.asarray(subgoal, dtype=np.float64)[:3])
    return {"x": x, "y": y, "theta": theta}


def clip_goal_navdp(goal: np.ndarray) -> np.ndarray:
    """NavDP's goal clip: every coordinate to [-10, 10] m, the forward one to [0, 10] m."""
    clipped = np.clip(np.asarray(goal, dtype=np.float32), -NAVDP_GOAL_CLIP_M, NAVDP_GOAL_CLIP_M)
    clipped[0] = np.clip(clipped[0], 0.0, NAVDP_GOAL_CLIP_M)
    return clipped


def clip_goal_xnavdp(goal: np.ndarray) -> np.ndarray:
    """X-NavDP's goal clip: the vector scaled down to 25 m when longer."""
    arr = np.asarray(goal, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr * (XNAVDP_GOAL_CLIP_M / norm) if norm > XNAVDP_GOAL_CLIP_M else arr


def to_chunk(trajectory: np.ndarray) -> list[list[float]]:
    """Waypoints `[x, y]` in meters (x forward, y left) from a model trajectory `(24, 3)`."""
    return np.asarray(trajectory, dtype=np.float64)[:, :2].tolist()


def turn_toward(goal: np.ndarray) -> list[list[float]]:
    """A one-point path behind and beside the robot, which the bridge's pure pursuit turns in place toward."""
    return [[-TURN_POINT_M, math.copysign(TURN_POINT_M, float(goal[1]))]]


def yaw_quaternion(theta: float) -> np.ndarray:
    """Scipy-order `[x, y, z, w]` quaternion of a yaw."""
    return np.array([0.0, 0.0, math.sin(theta / 2.0), math.cos(theta / 2.0)], dtype=np.float64)


def map_to_robot(pose: np.ndarray, points: list[tuple[float, float]]) -> list[list[float]]:
    """Map-frame points in the robot frame of `pose` = [x, y, theta]."""
    x, y, theta = (float(c) for c in pose[:3])
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return [[(px - x) * cos_t + (py - y) * sin_t, -(px - x) * sin_t + (py - y) * cos_t] for px, py in points]


class FrameQueue:
    """NavDP's RGB memory: the last 8 frames, zero frames in front until it fills."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.frames: list[np.ndarray] = []

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Model RGB input `(1, 8, 224, 224, 3)` after storing `frame` as the newest."""
        self.frames.append(frame)
        if len(self.frames) > MEMORY_SIZE:
            del self.frames[0]
        stacked = np.array(self.frames)
        padded = np.pad(stacked, ((MEMORY_SIZE - stacked.shape[0], 0), (0, 0), (0, 0), (0, 0)))
        return padded[np.newaxis]


class FrameHistory:
    """X-NavDP's RGB memory: 7 frames spread over the last 16, plus the current one."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.queue = np.zeros((_HISTORY_WINDOW, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)

    def push(self, frame: np.ndarray) -> np.ndarray:
        """Model RGB input `(1, 8, 224, 224, 3)`, then stores `frame` as the newest."""
        indices = np.linspace(0, _HISTORY_WINDOW - 1, MEMORY_SIZE - 1).astype(np.int64)
        sampled = np.concatenate([self.queue[indices], frame[np.newaxis]], axis=0)
        self.queue[:-1] = self.queue[1:]
        self.queue[-1] = frame
        return sampled[np.newaxis]


def _make_ref_denser(ref: np.ndarray, ratio: int = _DENSER_RATIO) -> np.ndarray:
    if len(ref) < 2:
        return ref
    x_orig = np.arange(len(ref))
    new_x = np.linspace(0, len(ref) - 1, num=len(ref) * ratio)
    fx = interp1d(x_orig, ref[:, 0], kind="linear")
    fy = interp1d(x_orig, ref[:, 1], kind="linear")
    return np.stack((fx(new_x), fy(new_x)), axis=1)


class Guidance:
    """X-NavDP's closed-loop state: the committed trajectory for RTC guidance and the stuck detector."""

    def __init__(self, network: NavDP_Policy_Embodiment, device: torch.device) -> None:
        self.network = network
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.last_pos = np.zeros(3, dtype=np.float64)
        self.last_quat = yaw_quaternion(0.0)
        self.last_trajectory = np.zeros((PREDICT_SIZE + 1, 3), dtype=np.float64)
        self.step_count = 0
        self.valid = False
        self.xy_history: collections.deque[np.ndarray] = collections.deque(maxlen=_STUCK_WINDOW)
        self.stuck = False

    def update_stuck(self, pos: np.ndarray) -> None:
        self.xy_history.append(np.asarray(pos[:2], dtype=np.float64).copy())
        if len(self.xy_history) < _STUCK_WINDOW:
            self.stuck = False
            return
        current = self.xy_history[-1]
        history = np.stack(list(self.xy_history)[:-1], axis=0)
        self.stuck = bool(np.sqrt(np.square(history - current[None, :]).sum(axis=-1)).max() < _STUCK_XY_THRESHOLD_M)

    def guidance_factor(self) -> np.ndarray:
        """Per-candidate guidance strength `(1, 8)`, zero while stuck."""
        factor = np.zeros((1, len(_GUIDANCE_FACTORS)), dtype=np.float32)
        if not self.stuck:
            factor[0] = _GUIDANCE_FACTORS
        return factor

    def previous_action(self, pos: np.ndarray, quat: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        """The committed trajectory ahead of the robot as velocities `(1, 24, 3)` and its valid length `(1,)`."""
        prev_actions = np.zeros((1, PREDICT_SIZE, 3), dtype=np.float32)
        segment_len = np.zeros(1, dtype=np.int32)
        if not self.valid:
            return torch.from_numpy(prev_actions).to(self.device), segment_len
        old_world = Rotation.from_quat(self.last_quat).apply(self.last_trajectory) + self.last_pos[None, :]
        old_xy = Rotation.from_quat(quat).inv().apply(old_world - pos[None, :])[:, :2]
        denser = _make_ref_denser(old_xy)
        distances = np.sqrt(np.sum(denser**2, axis=1))
        closest_idx_denser = int(distances.argmin())
        closest_distance = distances[closest_idx_denser]
        n_orig = old_xy.shape[0]
        closest_idx = int(np.round(closest_idx_denser * (n_orig - 1) / max(1, n_orig * _DENSER_RATIO - 1)))
        closest_idx = int(np.clip(closest_idx, 0, n_orig - 1))
        si = closest_idx + 1
        if si >= n_orig:
            return torch.from_numpy(prev_actions).to(self.device), segment_len
        segment_len[0] = n_orig - si
        if closest_distance > _ON_PATH_M:
            path = np.concatenate([np.zeros((1, 2)), old_xy[si:]], axis=0)
            path = np.concatenate([path, np.zeros((path.shape[0], 1))], axis=1)[None]
            weight = np.ones(path.shape[1])
            weight[:8] = 5.0
            weight[0] = 20.0
            velocities = torch.from_numpy(((path[:, 1:] - path[:, :-1]) * _VELOCITY_SCALE).astype(np.float32))
            smooth = self.network.smooth_trajectory(
                velocities.to(self.device),
                num_points=velocities.shape[1] + 1,
                smooth_factor=_SMOOTH_FACTOR,
                weight=weight,
            )
            prev_action = smooth.detach().cpu().numpy()[0]
        else:
            segment = denser[closest_idx_denser:]
            num_sample = PREDICT_SIZE + 1 - closest_idx
            inds = np.round(np.linspace(0, len(segment) - 1, num=num_sample, endpoint=True)).astype(int)
            sampled = segment[inds]
            velocities_xy = (sampled[1:] - sampled[:-1]) * _VELOCITY_SCALE
            zeros = np.zeros((velocities_xy.shape[0], 1), dtype=np.float32)
            prev_action = np.concatenate([velocities_xy, zeros], axis=1)
        prev_actions[0, : prev_action.shape[0]] = prev_action
        return torch.from_numpy(prev_actions).float().to(self.device), segment_len

    def direction_flipped(self, trajectory: np.ndarray) -> bool:
        """Upstream's replan pause trigger: stuck and the new first step reverses the committed one."""
        if not self.valid:
            return False
        return bool(float(trajectory[0, 0]) * float(self.last_trajectory[1, 0]) < 0.0 and self.stuck)

    def commit(self, trajectory: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> None:
        traj = np.concatenate([np.zeros((1, 3)), np.asarray(trajectory, dtype=np.float64)], axis=0)
        traj[:, 2] = 0.0
        self.last_pos = np.asarray(pos, dtype=np.float64)
        self.last_quat = np.asarray(quat, dtype=np.float64)
        self.last_trajectory = traj
        self.step_count += 1
        self.valid = self.step_count > _GUIDANCE_WARMUP_STEPS


def _load_state(path: pathlib.Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"navdp checkpoint missing at {path}, {_FETCH_HINT}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _load_into(network: torch.nn.Module, path: pathlib.Path) -> None:
    missing, unexpected = network.load_state_dict(_load_state(path), strict=False)
    if missing:
        raise ValueError(f"navdp: {path.name} lacks {len(missing)} tensors, e.g. {missing[:3]}")
    if unexpected:
        _log.warning("navdp: %s carries %d unused tensors, e.g. %s", path.name, len(unexpected), unexpected[:3])


class NavdpPolicy:
    """NavDP's point-goal server step: 16 denoised candidates, the critic's best, a turn when none is safe."""

    def __init__(
        self,
        device: torch.device,
        stop_threshold: float,
        checkpoint: pathlib.Path = _MODEL / "navdp_pretrain.ckpt",
        temporal_depth: int = _TEMPORAL_DEPTH,
    ) -> None:
        self.device = device
        self.stop_threshold = stop_threshold
        self.network = NavDP_Policy(
            image_size=IMAGE_SIZE,
            memory_size=MEMORY_SIZE,
            predict_size=PREDICT_SIZE,
            temporal_depth=temporal_depth,
            heads=_HEADS,
            token_dim=_TOKEN_DIM,
            device=device,
        )
        _load_into(self.network, checkpoint)
        self.network.to(device).eval()
        self.memory = FrameQueue()

    def reset(self) -> None:
        self.memory.reset()

    def predict(self, goal: np.ndarray, rgb: np.ndarray, depth: np.ndarray, robot_pose: np.ndarray) -> np.ndarray:
        """Trajectory `(24, 3)` in the robot frame for one observation."""
        images = self.memory.push(process_image(rgb))
        depths = process_depth(depth)[np.newaxis]
        goals = clip_goal_navdp(goal)[np.newaxis]
        sample_num = VARIANTS["navdp"].sample_num
        _, values, good, _ = self.network.predict_pointgoal_action(goals, images, depths, sample_num=sample_num)
        good = good[0]
        if values.max() < self.stop_threshold:
            good[:, :, 0] = 0.0
            good[:, :, 1] = np.sign(good[:, :, 1].mean())
        return good[0]


class XNavdpPolicy:
    """X-NavDP's point-goal server step: 8 candidates under RTC guidance, the twin critics' best."""

    def __init__(
        self,
        device: torch.device,
        embodiment: int,
        seed: int,
        checkpoint: pathlib.Path = _MODEL / "x-navdp_posttrain.ckpt",
        temporal_depth: int = _TEMPORAL_DEPTH,
    ) -> None:
        self.device = device
        self.embodiment = embodiment
        self.seed = seed
        self.network = NavDP_Policy_Embodiment(
            image_size=IMAGE_SIZE,
            memory_size=MEMORY_SIZE,
            predict_size=PREDICT_SIZE,
            temporal_depth=temporal_depth,
            heads=_HEADS,
            token_dim=_TOKEN_DIM,
            device=device,
        )
        _load_into(self.network, checkpoint)
        self.network.to(device).eval()
        self.memory = FrameHistory()
        self.guidance = Guidance(self.network, device)
        self.flipped = False
        self.reset()

    def reset(self) -> None:
        self.memory.reset()
        self.guidance.reset()
        self.flipped = False
        self.rng = np.random.default_rng(self.seed)

    def predict(self, goal: np.ndarray, rgb: np.ndarray, depth: np.ndarray, robot_pose: np.ndarray) -> np.ndarray:
        """Trajectory `(24, 3)` in the robot frame for one observation, `flipped` set when upstream would pause."""
        images = self.memory.push(process_image(rgb))
        depths = process_depth(depth)[np.newaxis]
        goals = clip_goal_xnavdp(goal)[np.newaxis]
        pos = np.array([float(robot_pose[0]), float(robot_pose[1]), 0.0])
        quat = yaw_quaternion(float(robot_pose[2]))
        self.guidance.update_stuck(pos)
        prev_action, segment_len = self.guidance.previous_action(pos, quat)
        sample_num = VARIANTS["x-navdp"].sample_num
        all_trajectories, _, good, _ = self.network.predict_pointgoal_action_with_guidance(
            goals,
            images,
            depths,
            sample_num=sample_num,
            valid_segment_len=segment_len,
            prev_action=prev_action,
            start_index=0,
            end_index=PREDICT_SIZE - 1,
            guidance_factor=self.guidance.guidance_factor(),
            guidance_step=_GUIDANCE_STEP,
            prefix_attention_schedule="exp",
            embodiment=self.embodiment,
        )
        chosen = good[0, 0]
        if self.guidance.stuck:
            chosen = all_trajectories[0, int(self.rng.integers(0, sample_num))].copy()
        self.flipped = self.guidance.direction_flipped(chosen)
        self.guidance.commit(chosen, pos, quat)
        return chosen


class Navdp:
    """The bridge-facing planner: goal bookkeeping, the hold-still cases and the replan pause."""

    def __init__(self, policy: NavdpPolicy | XNavdpPolicy, seed: int, flip_pause_s: float) -> None:
        self.policy = policy
        self.seed = seed
        self.flip_pause_s = flip_pause_s
        self.goal: dict | None = None
        self.held: list[tuple[float, float]] = []
        self.pause_until = 0.0

    def reset(self, initial_state: dict | None) -> None:
        state = initial_state or {}
        self.goal = state.get("goal_pose")
        self.held = []
        self.pause_until = 0.0
        torch.manual_seed(self.seed)
        self.policy.reset()

    def step(self, features: dict) -> Step:
        rgb = features.get("rgb")
        depth = features.get("depth")
        robot_pose = features.get("robot_pose")
        if self.goal is None or robot_pose is None or rgb is None or depth is None:
            return Step()
        if np.asarray(rgb).ndim != 3 or np.asarray(depth).ndim < 2:
            return Step()
        pose = np.asarray(robot_pose, dtype=np.float64)
        if self.held and time.monotonic() < self.pause_until:
            return Step(chunk=map_to_robot(pose, self.held))
        goal = goal_in_robot_frame(pose, steering_goal(features, self.goal))
        if isinstance(self.policy, NavdpPolicy) and goal[0] < 0.0:
            return Step(chunk=turn_toward(goal))
        trajectory = self.policy.predict(goal, rgb, depth, pose)
        chunk = to_chunk(trajectory)
        self.held = robot_to_map(pose, chunk)
        if isinstance(self.policy, XNavdpPolicy) and self.policy.flipped:
            self.pause_until = time.monotonic() + self.flip_pause_s
        return Step(chunk=chunk)


_planner: Navdp | None = None


def build(config: dict) -> Navdp:
    variant = variant_from_config(config)
    device = select_device(str(config.get("device", "auto")))
    seed = int(config.get("seed", 0))
    policy: NavdpPolicy | XNavdpPolicy
    if variant.name == "navdp":
        policy = NavdpPolicy(device, float(config.get("stop_threshold", -3.0)))
    else:
        policy = XNavdpPolicy(device, embodiment_from_config(config), seed)
    return Navdp(policy, seed, float(config.get("flip_pause_s", 1.5)))


def on_init(config: dict) -> None:
    global _planner
    _planner = build(config)
    _log.warning("navdp: %s loaded on %s", _planner.policy.network.__class__.__name__, _planner.policy.device)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
