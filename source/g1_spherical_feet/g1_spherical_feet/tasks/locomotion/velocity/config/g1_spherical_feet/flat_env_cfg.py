"""Flat velocity task configs for the local G1 fixed-roller-feet robot."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import torch

from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg, G1FlatEnvCfg_PLAY

from g1_spherical_feet.robots import (
    G1_FIXED_ROLLER_ACTUATOR_CFG,
    G1_FIXED_ROLLER_CFG,
    G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_A_CFG,
    G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_B_CFG,
    G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_C_CFG,
    G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_A_CFG,
    G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_B_CFG,
    G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_C_CFG,
    G1_SPHERICAL_FEET_CFG,
)


def pitch_drift_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize sagittal tilt via projected gravity in the robot frame."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.projected_gravity_b[:, 0])


def root_height_below_l2(
    env, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize only the portion of root height below a threshold."""
    asset = env.scene[asset_cfg.name]
    return torch.square(torch.clamp(threshold - asset.data.root_pos_w[:, 2], min=0.0))


def root_height_above_bonus(
    env, threshold: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward staying above a root-height threshold."""
    asset = env.scene[asset_cfg.name]
    return (asset.data.root_pos_w[:, 2] > threshold).float()


def forward_velocity_bonus(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward positive world-frame forward velocity."""
    asset = env.scene[asset_cfg.name]
    return torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)




def fast_forward_velocity_bonus(
    env,
    target_speed: float = 1.35,
    speed_cap: float = 1.8,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward high forward velocity while capping runaway reward growth."""
    asset = env.scene[asset_cfg.name]
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0, max=speed_cap)
    return torch.square(speed / max(target_speed, 1.0e-6))


def lateral_velocity_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize world-frame lateral velocity for distance-target straightness."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_w[:, 1])


def lateral_drift_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize drifting away from the reset y=0 line during forward-distance runs."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_pos_w[:, 1])


def yaw_rate_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize yaw spin while preserving small corrective heading motion."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_ang_vel_w[:, 2])



def base_yaw_rad(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return XYZ Euler yaw in radians from the wxyz root quaternion."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def heading_alignment_reward(
    env,
    std: float = math.radians(8.0),
    speed_gate_min: float = 0.5,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward keeping the base yaw aligned with the global +x sprint lane while moving."""
    asset = env.scene[asset_cfg.name]
    yaw = base_yaw_rad(env, asset_cfg)
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * torch.exp(-torch.square(yaw / max(std, 1.0e-6)))


def yaw_drift_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize accumulated yaw drift from the +x sprint lane."""
    return torch.square(base_yaw_rad(env, asset_cfg))


def path_straightness_reward(
    env,
    lateral_ratio_std: float = 0.035,
    speed_gate_min: float = 0.5,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward staying near the reset y=0 line as forward distance grows."""
    asset = env.scene[asset_cfg.name]
    x = torch.clamp(torch.abs(asset.data.root_pos_w[:, 0]), min=1.0)
    ratio = asset.data.root_pos_w[:, 1] / x
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * torch.exp(-torch.square(ratio / max(lateral_ratio_std, 1.0e-6)))




_CMU_FEATURE_CACHE: dict[str, dict[str, np.ndarray]] = {}
_DEFAULT_CMU_FEATURES_PATH = "/workspace/projects/g1_spherical_feet/data/cmu_mocap_processed/selected/features.npz"


def _cmu_features(path: str | None = None) -> dict[str, np.ndarray] | None:
    feature_path = path or os.environ.get("G1_CMU_MOTION_FEATURES", _DEFAULT_CMU_FEATURES_PATH)
    if not feature_path or not Path(feature_path).exists():
        return None
    if feature_path not in _CMU_FEATURE_CACHE:
        with np.load(feature_path) as data:
            _CMU_FEATURE_CACHE[feature_path] = {key: data[key].astype(np.float32) for key in data.files}
    return _CMU_FEATURE_CACHE[feature_path]


def _cmu_feature_profile(
    env,
    key: str,
    feature_path: str | None,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor | None:
    features = _cmu_features(feature_path)
    if not features or key not in features:
        return None
    arr = features[key]
    if arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    asset = env.scene[asset_cfg.name]
    device = asset.data.root_pos_w.device
    profile = torch.as_tensor(arr, device=device, dtype=torch.float32)
    idx = torch.remainder(env.episode_length_buf.to(device=device, dtype=torch.long), profile.shape[0])
    return profile[idx]


def _speed_gate(robot, min_speed: float, width: float = 0.45) -> torch.Tensor:
    return torch.clamp((robot.data.root_lin_vel_w[:, 0] - min_speed) / max(width, 1.0e-6), min=0.0, max=1.0)


def cmu_root_speed_profile_reward(
    env,
    std: float = 0.32,
    target_speed: float = 1.25,
    feature_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track the normalized CMU root speed profile while keeping absolute speed RL-controlled."""
    robot = env.scene[asset_cfg.name]
    target = _cmu_feature_profile(env, "root_speed_profile_norm", feature_path, asset_cfg)
    if target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    speed_norm = torch.clamp(robot.data.root_lin_vel_w[:, 0] / max(target_speed, 1.0e-6), min=0.0, max=1.8)
    return torch.exp(-torch.square((speed_norm - target) / max(std, 1.0e-6)))


def cmu_torso_rhythm_reward(
    env,
    std: float = 0.55,
    feature_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Softly track CMU torso rhythm using root pitch-rate proxy, not a fixed pose target."""
    robot = env.scene[asset_cfg.name]
    target = _cmu_feature_profile(env, "torso_pitch_rhythm_norm", feature_path, asset_cfg)
    if target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    robot_profile = torch.tanh(robot.data.root_ang_vel_w[:, 1] / 2.5)
    return _speed_gate(robot, 0.45) * torch.exp(-torch.square((robot_profile - target) / max(std, 1.0e-6)))


def cmu_joint_rhythm_reward(
    env,
    feature_key: str,
    joint_tokens: tuple[str, ...],
    std: float = 0.55,
    max_vel: float = 8.0,
    min_speed: float = 0.45,
    feature_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track a normalized CMU rhythm curve with matching G1 joint velocity groups."""
    robot = env.scene[asset_cfg.name]
    target = _cmu_feature_profile(env, feature_key, feature_path, asset_cfg)
    if target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    ids = _ids_with_any_tokens(robot.joint_names, *joint_tokens)
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    robot_profile = torch.tanh(robot.data.joint_vel[:, ids].mean(dim=1) / max(max_vel, 1.0e-6))
    return _speed_gate(robot, min_speed) * torch.exp(-torch.square((robot_profile - target) / max(std, 1.0e-6)))


def cmu_arm_leg_antiphase_reward(
    env,
    std: float = 0.50,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Encourage arm and leg velocity phases to oppose each other without forcing large swings."""
    robot = env.scene[asset_cfg.name]
    left_arm_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder") + _ids_with_tokens(robot.joint_names, "left", "elbow")
    right_arm_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder") + _ids_with_tokens(robot.joint_names, "right", "elbow")
    left_leg_ids = _ids_with_tokens(robot.joint_names, "left", "hip", "pitch") + _ids_with_tokens(robot.joint_names, "left", "knee")
    right_leg_ids = _ids_with_tokens(robot.joint_names, "right", "hip", "pitch") + _ids_with_tokens(robot.joint_names, "right", "knee")
    if not (left_arm_ids and right_arm_ids and left_leg_ids and right_leg_ids):
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    arm_phase = torch.tanh((_mean_joint_value(robot, left_arm_ids, "joint_vel") - _mean_joint_value(robot, right_arm_ids, "joint_vel")) / 8.0)
    leg_phase = torch.tanh((_mean_joint_value(robot, left_leg_ids, "joint_vel") - _mean_joint_value(robot, right_leg_ids, "joint_vel")) / 8.0)
    return _speed_gate(robot, min_speed) * torch.exp(-torch.square((arm_phase + leg_phase) / max(std, 1.0e-6)))


_CMU_UPPER_TARGET_CACHE: dict[str, dict[str, np.ndarray]] = {}
_DEFAULT_CMU_UPPER_TARGETS_PATH = "/workspace/projects/g1_spherical_feet/data/cmu_mocap_processed/selected_v2/g1_upper_body_targets_v1.npz"


def _cmu_upper_targets(path: str | None = None) -> dict[str, np.ndarray] | None:
    target_path = path or os.environ.get("G1_CMU_UPPER_BODY_TARGETS", _DEFAULT_CMU_UPPER_TARGETS_PATH)
    if not target_path or not Path(target_path).exists():
        return None
    if target_path not in _CMU_UPPER_TARGET_CACHE:
        with np.load(target_path) as data:
            _CMU_UPPER_TARGET_CACHE[target_path] = {key: data[key].astype(np.float32) for key in data.files}
    return _CMU_UPPER_TARGET_CACHE[target_path]


def _cmu_upper_target_profile(
    env,
    key: str,
    target_path: str | None,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor | None:
    targets = _cmu_upper_targets(target_path)
    if not targets or key not in targets:
        return None
    arr = targets[key]
    if arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    robot = env.scene[asset_cfg.name]
    device = robot.data.root_pos_w.device
    profile = torch.as_tensor(arr.reshape(-1), device=device, dtype=torch.float32)
    idx = torch.remainder(env.episode_length_buf.to(device=device, dtype=torch.long), profile.shape[0])
    return profile[idx]


def cmu_upper_body_joint_target_reward(
    env,
    joint_name: str,
    target_key: str | None = None,
    std: float = 0.28,
    min_speed: float = 0.35,
    target_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weakly track inspected safe CMU-derived upper-body G1 joint targets."""
    robot = env.scene[asset_cfg.name]
    key = target_key or joint_name
    target = _cmu_upper_target_profile(env, key, target_path, asset_cfg)
    if target is None or joint_name not in robot.joint_names:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    joint_id = robot.joint_names.index(joint_name)
    actual = robot.data.joint_pos[:, joint_id]
    return _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual - target) / max(std, 1.0e-6)))


def cmu_upper_body_joint_velocity_rhythm_reward(
    env,
    left_joint_name: str,
    right_joint_name: str,
    left_target_key: str,
    right_target_key: str,
    std: float = 0.65,
    min_speed: float = 0.35,
    target_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track target left/right rhythm direction, not exact lower-body or full-body pose."""
    robot = env.scene[asset_cfg.name]
    if left_joint_name not in robot.joint_names or right_joint_name not in robot.joint_names:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    left_target = _cmu_upper_target_profile(env, left_target_key, target_path, asset_cfg)
    right_target = _cmu_upper_target_profile(env, right_target_key, target_path, asset_cfg)
    left_next = _cmu_upper_target_profile(env, left_target_key + "__next_missing", target_path, asset_cfg)
    if left_target is None or right_target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    # Use centered left-right pose as a phase proxy. This avoids forcing large arm velocity amplitudes.
    target_phase = torch.tanh((left_target - right_target) / 0.35)
    left_id = robot.joint_names.index(left_joint_name)
    right_id = robot.joint_names.index(right_joint_name)
    actual_phase = torch.tanh((robot.data.joint_pos[:, left_id] - robot.data.joint_pos[:, right_id]) / 0.35)
    return _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual_phase - target_phase) / max(std, 1.0e-6)))



def _joint_default_pos(robot, joint_id: int) -> torch.Tensor:
    default = getattr(robot.data, "default_joint_pos", None)
    if default is None:
        return torch.zeros(robot.data.joint_pos.shape[0], device=robot.data.joint_pos.device)
    if default.ndim == 2:
        return default[:, joint_id]
    return torch.full_like(robot.data.joint_pos[:, joint_id], float(default[joint_id]))


def safe_arm_mask_reward(
    env,
    min_hand_torso_distance: float = 0.20,
    min_elbow_torso_distance: float = 0.17,
    min_hand_leg_distance: float = 0.18,
    center_margin: float = 0.065,
    right_front_margin: float = 0.035,
    right_inward_margin: float = 0.015,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Return 1 when arm posture is safe enough for CMU residual style rewards."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    root_y = robot.data.root_pos_w[:, 1]
    torso = pts["torso"]
    legs = pts["legs"]
    device = robot.data.root_pos_w.device

    safe = torch.ones(robot.data.root_pos_w.shape[0], device=device, dtype=torch.bool)
    for name in ("left_hand", "right_hand"):
        safe = safe & (torch.linalg.norm(pts[name] - torso, dim=1) > min_hand_torso_distance)
        safe = safe & (torch.linalg.norm(pts[name] - legs, dim=1) > min_hand_leg_distance)
    for name in ("left_forearm", "right_forearm"):
        safe = safe & (torch.linalg.norm(pts[name] - torso, dim=1) > min_elbow_torso_distance)
        safe = safe & (torch.linalg.norm(pts[name] - legs, dim=1) > min_hand_leg_distance)

    left_cross = torch.zeros_like(root_y, dtype=torch.bool)
    right_cross = torch.zeros_like(root_y, dtype=torch.bool)
    for name in ("left_hand", "left_forearm"):
        left_cross = left_cross | (pts[name][:, 1] < root_y + center_margin)
    for name in ("right_hand", "right_forearm"):
        right_cross = right_cross | (pts[name][:, 1] > root_y - center_margin)
    safe = safe & (~left_cross) & (~right_cross)

    right_front = torch.zeros_like(root_y, dtype=torch.bool)
    for name in ("right_hand", "right_forearm"):
        forward = pts[name][:, 0] > torso[:, 0] + right_front_margin
        inward = pts[name][:, 1] > root_y - right_inward_margin
        right_front = right_front | (forward & inward)
    safe = safe & (~right_front)

    contact_sensor = env.scene.sensors.get(contact_sensor_cfg.name, None) if hasattr(env.scene, "sensors") else None
    if contact_sensor is not None:
        _, _, _, _, arm_body_ids = _left_right_arm_body_ids(robot)
        contact_ids = [
            idx for idx, name in enumerate(contact_sensor.body_names)
            if idx in arm_body_ids or any(t in name.lower() for t in ("shoulder", "elbow", "wrist", "palm", "hand"))
        ]
        if contact_ids:
            forces = torch.linalg.norm(contact_sensor.data.net_forces_w[:, contact_ids], dim=-1)
            safe = safe & (forces.max(dim=1).values <= contact_threshold)
    return safe.float()


def cmu_residual_upper_body_joint_reward(
    env,
    joint_name: str,
    target_key: str | None = None,
    residual_scale: float = 0.30,
    std: float = 0.55,
    min_speed: float = 0.45,
    target_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Tiny default-pose residual target reward gated by arm safety."""
    robot = env.scene[asset_cfg.name]
    key = target_key or joint_name
    target = _cmu_upper_target_profile(env, key, target_path, asset_cfg)
    if target is None or joint_name not in robot.joint_names:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    joint_id = robot.joint_names.index(joint_name)
    default = _joint_default_pos(robot, joint_id)
    residual_target = default + residual_scale * (target - default)
    actual = robot.data.joint_pos[:, joint_id]
    safe_gate = safe_arm_mask_reward(env, asset_cfg=asset_cfg)
    return safe_gate * _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual - residual_target) / max(std, 1.0e-6)))


def cmu_residual_upper_body_phase_reward(
    env,
    left_joint_name: str,
    right_joint_name: str,
    left_target_key: str,
    right_target_key: str,
    std: float = 1.00,
    min_speed: float = 0.45,
    target_path: str | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weak safe-gated left/right upper-body phase style reward, not angle tracking."""
    robot = env.scene[asset_cfg.name]
    if left_joint_name not in robot.joint_names or right_joint_name not in robot.joint_names:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    left_target = _cmu_upper_target_profile(env, left_target_key, target_path, asset_cfg)
    right_target = _cmu_upper_target_profile(env, right_target_key, target_path, asset_cfg)
    if left_target is None or right_target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    left_id = robot.joint_names.index(left_joint_name)
    right_id = robot.joint_names.index(right_joint_name)
    left_default = _joint_default_pos(robot, left_id)
    right_default = _joint_default_pos(robot, right_id)
    target_phase = torch.tanh(((left_target - left_default) - (right_target - right_default)) / 0.45)
    actual_phase = torch.tanh(((robot.data.joint_pos[:, left_id] - left_default) - (robot.data.joint_pos[:, right_id] - right_default)) / 0.45)
    safe_gate = safe_arm_mask_reward(env, asset_cfg=asset_cfg)
    return safe_gate * _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual_phase - target_phase) / max(std, 1.0e-6)))


def cmu_residual_arm_leg_antiphase_reward(
    env,
    std: float = 0.85,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Safe-gated version of arm-leg anti-phase style reward."""
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * cmu_arm_leg_antiphase_reward(env, std=std, min_speed=min_speed, asset_cfg=asset_cfg)



def _g1_leg_phase(
    env,
    phase_offset: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Estimate gait phase from G1 hip/knee oscillation instead of CMU frame time."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "hip", "pitch") + _ids_with_tokens(robot.joint_names, "left", "knee")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "hip", "pitch") + _ids_with_tokens(robot.joint_names, "right", "knee")
    if not left_ids or not right_ids:
        raw = torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    else:
        pos_phase = _mean_joint_value(robot, left_ids, "joint_pos") - _mean_joint_value(robot, right_ids, "joint_pos")
        vel_phase = _mean_joint_value(robot, left_ids, "joint_vel") - _mean_joint_value(robot, right_ids, "joint_vel")
        raw = (torch.atan2(vel_phase, pos_phase + 1.0e-6) + math.pi) / (2.0 * math.pi)
    return torch.remainder(raw + phase_offset, 1.0)


def _cmu_upper_target_profile_from_phase(
    env,
    key: str,
    phase: torch.Tensor,
    target_path: str | None,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor | None:
    targets = _cmu_upper_targets(target_path)
    if not targets or key not in targets:
        return None
    arr = targets[key]
    if arr.ndim == 0 or arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = arr.reshape(arr.shape[0], -1).mean(axis=1)
    robot = env.scene[asset_cfg.name]
    profile = torch.as_tensor(arr.reshape(-1), device=robot.data.root_pos_w.device, dtype=torch.float32)
    idx = torch.remainder(torch.round(phase * float(profile.shape[0] - 1)).to(torch.long), profile.shape[0])
    return profile[idx]


def cmu_v2_hand_relative_trajectory_reward(
    env,
    phase_offset: float = 0.5,
    target_path: str | None = None,
    std: float = 0.80,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Task-space arm swing: hands alternate fore-aft relative to torso with G1 leg phase."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    torso = pts["torso"]
    left_rel_x = pts["left_hand"][:, 0] - torso[:, 0]
    right_rel_x = pts["right_hand"][:, 0] - torso[:, 0]
    actual_phase = torch.tanh((left_rel_x - right_rel_x) / 0.28)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    left_target = _cmu_upper_target_profile_from_phase(env, "left_shoulder_pitch_joint", phase, target_path, asset_cfg)
    right_target = _cmu_upper_target_profile_from_phase(env, "right_shoulder_pitch_joint", phase, target_path, asset_cfg)
    if left_target is None or right_target is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    target_phase = torch.tanh((left_target - right_target) / 0.35)
    amp = 0.5 * (torch.abs(left_rel_x) + torch.abs(right_rel_x))
    amp_gate = torch.exp(-torch.square((amp - 0.20) / 0.22))
    safe_gate = safe_arm_mask_reward(env, asset_cfg=asset_cfg)
    return safe_gate * _speed_gate(robot, min_speed) * amp_gate * torch.exp(-torch.square((actual_phase - target_phase) / max(std, 1.0e-6)))


def cmu_v2_elbow_bend_range_reward(
    env,
    target_elbow_bend: float = 0.95,
    std: float = 0.55,
    min_elbow_bend: float = 0.25,
    max_elbow_bend: float = 1.75,
    min_speed: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward naturally bent elbows without forcing exact CMU elbow angles."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, "elbow", "pitch")
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    elbow = torch.abs(robot.data.joint_pos[:, ids])
    in_range = ((elbow > min_elbow_bend) & (elbow < max_elbow_bend)).float().mean(dim=1)
    mean_bend = elbow.mean(dim=1)
    natural = torch.exp(-torch.square((mean_bend - target_elbow_bend) / max(std, 1.0e-6)))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * in_range * natural


def cmu_v2_arm_compact_sprint_posture_reward(
    env,
    min_hand_torso: float = 0.20,
    max_hand_torso: float = 0.48,
    max_lateral: float = 0.38,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward compact but usable sprint arm carriage in task space."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    torso = pts["torso"]
    root_y = robot.data.root_pos_w[:, 1]
    hand_dist = 0.5 * (torch.linalg.norm(pts["left_hand"] - torso, dim=1) + torch.linalg.norm(pts["right_hand"] - torso, dim=1))
    too_close = torch.clamp(min_hand_torso - hand_dist, min=0.0)
    too_far = torch.clamp(hand_dist - max_hand_torso, min=0.0)
    dist_score = torch.exp(-18.0 * (torch.square(too_close) + torch.square(too_far)))
    lateral = 0.5 * (torch.abs(pts["left_hand"][:, 1] - root_y) + torch.abs(pts["right_hand"][:, 1] - root_y))
    lateral_score = torch.clamp((max_lateral - lateral) / max(max_lateral, 1.0e-6), min=0.0, max=1.0)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * dist_score * lateral_score


def cmu_v2_arm_leg_phase_reward(
    env,
    phase_offset: float = 0.5,
    std: float = 0.75,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward opposite arm/leg phase using G1 leg phase as the master clock."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    torso = pts["torso"]
    arm_phase = torch.tanh(((pts["left_hand"][:, 0] - torso[:, 0]) - (pts["right_hand"][:, 0] - torso[:, 0])) / 0.28)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    target = torch.sin(2.0 * math.pi * phase)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * torch.exp(-torch.square((arm_phase - target) / max(std, 1.0e-6)))


def cmu_v2_style_similarity_reward(
    env,
    phase_offset: float = 0.5,
    target_path: str | None = None,
    std: float = 0.95,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Loose task-space style similarity to CMU upper-body rhythm, not exact joint tracking."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    torso = pts["torso"]
    rel_hand = torch.tanh(((pts["left_hand"][:, 0] - torso[:, 0]) - (pts["right_hand"][:, 0] - torso[:, 0])) / 0.30)
    rel_elbow = torch.tanh(((pts["left_forearm"][:, 0] - torso[:, 0]) - (pts["right_forearm"][:, 0] - torso[:, 0])) / 0.24)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    l_sh = _cmu_upper_target_profile_from_phase(env, "left_shoulder_pitch_joint", phase, target_path, asset_cfg)
    r_sh = _cmu_upper_target_profile_from_phase(env, "right_shoulder_pitch_joint", phase, target_path, asset_cfg)
    l_el = _cmu_upper_target_profile_from_phase(env, "left_elbow_pitch_joint", phase, target_path, asset_cfg)
    r_el = _cmu_upper_target_profile_from_phase(env, "right_elbow_pitch_joint", phase, target_path, asset_cfg)
    if any(v is None for v in (l_sh, r_sh, l_el, r_el)):
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    target_hand = torch.tanh((l_sh - r_sh) / 0.35)
    target_elbow = torch.tanh((l_el - r_el) / 0.55)
    err = 0.65 * torch.square(rel_hand - target_hand) + 0.35 * torch.square(rel_elbow - target_elbow)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * torch.exp(-err / max(std * std, 1.0e-6))

def _ids_with_tokens(names: list[str], *tokens: str) -> list[int]:
    ids: list[int] = []
    lowered_tokens = tuple(token.lower() for token in tokens)
    for idx, name in enumerate(names):
        low = name.lower()
        if all(token in low for token in lowered_tokens):
            ids.append(idx)
    return ids


def _ids_with_any_tokens(names: list[str], *tokens: str) -> list[int]:
    ids: list[int] = []
    lowered_tokens = tuple(token.lower() for token in tokens)
    for idx, name in enumerate(names):
        low = name.lower()
        if any(token in low for token in lowered_tokens):
            ids.append(idx)
    return ids


def _mean_joint_value(robot, ids: list[int], attr: str) -> torch.Tensor:
    data = getattr(robot.data, attr)
    if not ids:
        return torch.zeros(data.shape[0], device=data.device)
    return data[:, ids].mean(dim=1)


def _mean_body_pos(robot, ids: list[int]) -> torch.Tensor:
    if not ids:
        return robot.data.root_pos_w
    return robot.data.body_pos_w[:, ids].mean(dim=1)


def _left_right_arm_body_ids(robot) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    left_hand = _ids_with_tokens(robot.body_names, "left", "palm") + _ids_with_tokens(robot.body_names, "left", "hand")
    right_hand = _ids_with_tokens(robot.body_names, "right", "palm") + _ids_with_tokens(robot.body_names, "right", "hand")
    left_forearm = _ids_with_tokens(robot.body_names, "left", "elbow") + _ids_with_tokens(robot.body_names, "left", "wrist")
    right_forearm = _ids_with_tokens(robot.body_names, "right", "elbow") + _ids_with_tokens(robot.body_names, "right", "wrist")
    arm_ids = _ids_with_any_tokens(robot.body_names, "shoulder", "elbow", "wrist", "palm", "hand")
    return left_hand, right_hand, left_forearm, right_forearm, arm_ids


def arm_compactness_reward(
    env,
    min_speed: float = 0.7,
    max_hand_lateral: float = 0.38,
    target_elbow_bend: float = 0.85,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward compact, bent-arm carriage near the torso rather than large arm swings."""
    robot = env.scene[asset_cfg.name]
    left_hand_ids, right_hand_ids, _, _, _ = _left_right_arm_body_ids(robot)
    left_hand = _mean_body_pos(robot, left_hand_ids)
    right_hand = _mean_body_pos(robot, right_hand_ids)
    root_y = robot.data.root_pos_w[:, 1]
    lateral = 0.5 * (torch.abs(left_hand[:, 1] - root_y) + torch.abs(right_hand[:, 1] - root_y))
    lateral_score = torch.clamp((max_hand_lateral - lateral) / max(max_hand_lateral, 1.0e-6), min=0.0, max=1.0)

    elbow_ids = _ids_with_tokens(robot.joint_names, "elbow")
    if elbow_ids:
        elbow_abs = torch.abs(robot.data.joint_pos[:, elbow_ids]).mean(dim=1)
        elbow_score = torch.exp(-torch.square((elbow_abs - target_elbow_bend) / 0.55))
    else:
        elbow_score = torch.ones_like(lateral_score)

    shoulder_roll_ids = _ids_with_tokens(robot.joint_names, "shoulder", "roll")
    shoulder_yaw_ids = _ids_with_tokens(robot.joint_names, "shoulder", "yaw")
    shoulder_penalty = torch.zeros_like(lateral_score)
    if shoulder_roll_ids:
        shoulder_penalty = shoulder_penalty + torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, shoulder_roll_ids]) - 0.45, min=0.0)), dim=1)
    if shoulder_yaw_ids:
        shoulder_penalty = shoulder_penalty + torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, shoulder_yaw_ids]) - 0.65, min=0.0)), dim=1)
    shoulder_score = torch.exp(-2.0 * shoulder_penalty)

    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - min_speed) / 0.45, min=0.0, max=1.0)
    return speed_gate * lateral_score * elbow_score * shoulder_score


def arm_crossing_l2(
    env,
    center_margin: float = 0.04,
    min_hand_separation: float = 0.14,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hands/forearms crossing the body centerline or collapsing into each other."""
    robot = env.scene[asset_cfg.name]
    left_hand_ids, right_hand_ids, left_forearm_ids, right_forearm_ids, _ = _left_right_arm_body_ids(robot)
    left_hand = _mean_body_pos(robot, left_hand_ids)
    right_hand = _mean_body_pos(robot, right_hand_ids)
    left_forearm = _mean_body_pos(robot, left_forearm_ids)
    right_forearm = _mean_body_pos(robot, right_forearm_ids)
    root_y = robot.data.root_pos_w[:, 1]

    left_cross = torch.clamp((root_y + center_margin) - left_hand[:, 1], min=0.0)
    right_cross = torch.clamp(right_hand[:, 1] - (root_y - center_margin), min=0.0)
    forearm_left_cross = torch.clamp((root_y + center_margin * 0.5) - left_forearm[:, 1], min=0.0)
    forearm_right_cross = torch.clamp(right_forearm[:, 1] - (root_y - center_margin * 0.5), min=0.0)
    hand_dist = torch.linalg.norm(left_hand - right_hand, dim=1)
    forearm_dist = torch.linalg.norm(left_forearm - right_forearm, dim=1)
    close_penalty = torch.square(torch.clamp(min_hand_separation - hand_dist, min=0.0))
    close_penalty = close_penalty + torch.square(torch.clamp(min_hand_separation - forearm_dist, min=0.0))
    return torch.square(left_cross) + torch.square(right_cross) + torch.square(forearm_left_cross) + torch.square(forearm_right_cross) + close_penalty


def arm_leg_proximity_l2(
    env,
    min_distance: float = 0.11,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize arms getting too close to the torso/pelvis or legs, a precursor to tangling."""
    robot = env.scene[asset_cfg.name]
    left_hand_ids, right_hand_ids, left_forearm_ids, right_forearm_ids, _ = _left_right_arm_body_ids(robot)
    arm_points = [
        _mean_body_pos(robot, left_hand_ids),
        _mean_body_pos(robot, right_hand_ids),
        _mean_body_pos(robot, left_forearm_ids),
        _mean_body_pos(robot, right_forearm_ids),
    ]
    torso_ids = _ids_with_any_tokens(robot.body_names, "torso", "pelvis")
    leg_ids = _ids_with_any_tokens(robot.body_names, "hip", "thigh", "knee")
    body_points = [_mean_body_pos(robot, torso_ids), _mean_body_pos(robot, leg_ids)]
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    for arm_point in arm_points:
        for body_point in body_points:
            dist = torch.linalg.norm(arm_point - body_point, dim=1)
            penalty = penalty + torch.square(torch.clamp(min_distance - dist, min=0.0))
    return penalty


def _arm_guard_points(robot) -> dict[str, torch.Tensor]:
    left_hand_ids, right_hand_ids, left_forearm_ids, right_forearm_ids, _ = _left_right_arm_body_ids(robot)
    return {
        "left_hand": _mean_body_pos(robot, left_hand_ids),
        "right_hand": _mean_body_pos(robot, right_hand_ids),
        "left_forearm": _mean_body_pos(robot, left_forearm_ids),
        "right_forearm": _mean_body_pos(robot, right_forearm_ids),
        "torso": _mean_body_pos(robot, _ids_with_any_tokens(robot.body_names, "torso", "pelvis")),
        "legs": _mean_body_pos(robot, _ids_with_any_tokens(robot.body_names, "hip", "thigh", "knee")),
    }


def right_arm_front_of_torso_l2(
    env,
    front_margin: float = 0.04,
    inward_margin: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the right hand/forearm diving forward and inward across the torso line."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    root_y = robot.data.root_pos_w[:, 1]
    torso = pts["torso"]
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    for name in ("right_hand", "right_forearm"):
        point = pts[name]
        forward = torch.clamp(point[:, 0] - torso[:, 0] - front_margin, min=0.0)
        inward = torch.clamp(point[:, 1] - (root_y - inward_margin), min=0.0)
        penalty = penalty + torch.square(forward) * (1.0 + 4.0 * torch.clamp(inward, min=0.0)) + torch.square(inward)
    return penalty


def arm_cross_midline_l2(
    env,
    center_margin: float = 0.055,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hands and forearms crossing too far over the body centerline."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    root_y = robot.data.root_pos_w[:, 1]
    left_cross = torch.zeros_like(root_y)
    right_cross = torch.zeros_like(root_y)
    for name in ("left_hand", "left_forearm"):
        left_cross = left_cross + torch.square(torch.clamp((root_y + center_margin) - pts[name][:, 1], min=0.0))
    for name in ("right_hand", "right_forearm"):
        right_cross = right_cross + torch.square(torch.clamp(pts[name][:, 1] - (root_y - center_margin), min=0.0))
    return left_cross + right_cross


def hand_torso_proximity_l2(
    env,
    min_distance: float = 0.18,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hands/forearms getting too close to torso or pelvis without requiring contact."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    for name in ("left_hand", "right_hand", "left_forearm", "right_forearm"):
        dist = torch.linalg.norm(pts[name] - pts["torso"], dim=1)
        penalty = penalty + torch.square(torch.clamp(min_distance - dist, min=0.0))
    return penalty


def hand_leg_proximity_l2(
    env,
    min_distance: float = 0.16,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize hands/forearms approaching hips/thighs/knees without requiring contact."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    for name in ("left_hand", "right_hand", "left_forearm", "right_forearm"):
        dist = torch.linalg.norm(pts[name] - pts["legs"], dim=1)
        penalty = penalty + torch.square(torch.clamp(min_distance - dist, min=0.0))
    return penalty


def compact_elbow_bent_posture_reward(
    env,
    target_elbow_bend: float = 0.85,
    std: float = 0.45,
    max_hand_lateral: float = 0.34,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weakly reward compact, bent elbows as a safe support posture, not propulsion."""
    robot = env.scene[asset_cfg.name]
    pts = _arm_guard_points(robot)
    root_y = robot.data.root_pos_w[:, 1]
    lateral = 0.5 * (torch.abs(pts["left_hand"][:, 1] - root_y) + torch.abs(pts["right_hand"][:, 1] - root_y))
    lateral_score = torch.clamp((max_hand_lateral - lateral) / max(max_hand_lateral, 1.0e-6), min=0.0, max=1.0)
    elbow_ids = _ids_with_tokens(robot.joint_names, "elbow")
    if elbow_ids:
        elbow_abs = torch.abs(robot.data.joint_pos[:, elbow_ids]).mean(dim=1)
        elbow_score = torch.exp(-torch.square((elbow_abs - target_elbow_bend) / max(std, 1.0e-6)))
    else:
        elbow_score = torch.ones_like(lateral_score)
    return lateral_score * elbow_score


def arm_ground_contact_l1(
    env,
    threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize hand/arm/elbow contacts. Feet remain the only acceptable ground contact."""
    robot = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    _, _, _, _, arm_body_ids = _left_right_arm_body_ids(robot)
    contact_ids = [
        idx for idx, name in enumerate(contact_sensor.body_names)
        if idx in arm_body_ids or any(t in name.lower() for t in ("shoulder", "elbow", "wrist", "palm", "hand"))
    ]
    if not contact_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    forces = torch.linalg.norm(contact_sensor.data.net_forces_w[:, contact_ids], dim=-1)
    return torch.clamp(forces - threshold, min=0.0).sum(dim=1)


def arm_leg_rhythm_reward(
    env,
    min_speed: float = 0.7,
    scale: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weakly reward opposite arm/leg fore-aft rhythm without enforcing a large swing."""
    robot = env.scene[asset_cfg.name]
    left_hand_ids, right_hand_ids, _, _, _ = _left_right_arm_body_ids(robot)
    left_foot_ids, right_foot_ids = _foot_body_ids(robot)
    left_hand = _mean_body_pos(robot, left_hand_ids)
    right_hand = _mean_body_pos(robot, right_hand_ids)
    left_foot = _mean_body_pos(robot, left_foot_ids)
    right_foot = _mean_body_pos(robot, right_foot_ids)
    leg_phase = left_foot[:, 0] - right_foot[:, 0]
    arm_phase = right_hand[:, 0] - left_hand[:, 0]
    phase_score = 0.5 * (torch.tanh((leg_phase * arm_phase) / max(scale * scale, 1.0e-6)) + 1.0)
    arm_span = torch.abs(arm_phase)
    compact_gate = torch.clamp((0.35 - arm_span) / 0.35, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - min_speed) / 0.45, min=0.0, max=1.0)
    return speed_gate * compact_gate * phase_score


def arm_excess_l2(
    env,
    max_shoulder_pitch: float = 1.15,
    max_shoulder_roll: float = 0.55,
    max_shoulder_yaw: float = 0.75,
    max_shoulder_vel: float = 5.5,
    min_elbow_bend: float = 0.18,
    max_elbow_bend: float = 1.65,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize flailing, T-pose spread, straight elbows, and over-large arm excursions."""
    robot = env.scene[asset_cfg.name]
    device = robot.data.root_pos_w.device
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=device)
    for tokens, limit in (
        (("shoulder", "pitch"), max_shoulder_pitch),
        (("shoulder", "roll"), max_shoulder_roll),
        (("shoulder", "yaw"), max_shoulder_yaw),
    ):
        ids = _ids_with_tokens(robot.joint_names, *tokens)
        if ids:
            penalty = penalty + torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, ids]) - limit, min=0.0)), dim=1)
    shoulder_ids = _ids_with_tokens(robot.joint_names, "shoulder")
    if shoulder_ids:
        penalty = penalty + 0.15 * torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_vel[:, shoulder_ids]) - max_shoulder_vel, min=0.0)), dim=1)
    elbow_ids = _ids_with_tokens(robot.joint_names, "elbow")
    if elbow_ids:
        elbow_abs = torch.abs(robot.data.joint_pos[:, elbow_ids])
        straight = torch.square(torch.clamp(min_elbow_bend - elbow_abs, min=0.0))
        over_bent = torch.square(torch.clamp(elbow_abs - max_elbow_bend, min=0.0))
        penalty = penalty + torch.mean(straight + over_bent, dim=1)
    return penalty


def arm_swing_amplitude_reward(
    env,
    min_speed: float = 0.7,
    target_vel: float = 3.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward dynamic shoulder-pitch motion during sprinting without prescribing a static arm pose."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch")
    arm_vel = 0.5 * (
        torch.abs(_mean_joint_value(robot, left_ids, "joint_vel"))
        + torch.abs(_mean_joint_value(robot, right_ids, "joint_vel"))
    )
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - min_speed) / 0.45, min=0.0, max=1.0)
    return speed_gate * torch.clamp(arm_vel / max(target_vel, 1.0e-6), min=0.0, max=1.0)


def arm_swing_excess_l2(
    env,
    max_vel: float = 7.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize flailing shoulder-pitch velocity above a broad sprinting envelope."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, "shoulder", "pitch")
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    excess = torch.clamp(torch.abs(robot.data.joint_vel[:, ids]) - max_vel, min=0.0)
    return torch.mean(torch.square(excess), dim=1)


def arm_anti_phase_reward(
    env,
    min_speed: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward left/right arm opposition and loose arm-leg anti-phase during running."""
    robot = env.scene[asset_cfg.name]
    left_arm = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch"), "joint_vel")
    right_arm = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch"), "joint_vel")
    left_hip = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "left", "hip", "pitch"), "joint_vel")
    right_hip = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "right", "hip", "pitch"), "joint_vel")
    eps = 1.0e-6
    arm_opp = torch.relu(-(left_arm * right_arm)) / (torch.abs(left_arm * right_arm) + eps)
    cross_phase = 0.5 * (
        torch.relu(-(left_arm * right_hip)) / (torch.abs(left_arm * right_hip) + eps)
        + torch.relu(-(right_arm * left_hip)) / (torch.abs(right_arm * left_hip) + eps)
    )
    arm_activity = torch.clamp((torch.abs(left_arm) + torch.abs(right_arm)) / 4.0, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - min_speed) / 0.45, min=0.0, max=1.0)
    return speed_gate * arm_activity * (0.65 * arm_opp + 0.35 * cross_phase)


def arm_posture_guard_l2(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize broad T-pose-like arm spread and extreme elbow configurations."""
    robot = env.scene[asset_cfg.name]
    shoulder_roll_ids = _ids_with_tokens(robot.joint_names, "shoulder", "roll")
    shoulder_yaw_ids = _ids_with_tokens(robot.joint_names, "shoulder", "yaw")
    elbow_ids = _ids_with_tokens(robot.joint_names, "elbow")
    device = robot.data.root_pos_w.device
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=device)
    if shoulder_roll_ids:
        penalty = penalty + torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, shoulder_roll_ids]) - 0.75, min=0.0)), dim=1)
    if shoulder_yaw_ids:
        penalty = penalty + 0.5 * torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, shoulder_yaw_ids]) - 0.95, min=0.0)), dim=1)
    if elbow_ids:
        penalty = penalty + 0.25 * torch.mean(torch.square(torch.clamp(torch.abs(robot.data.joint_pos[:, elbow_ids]) - 1.55, min=0.0)), dim=1)
    return penalty


def good_low_forward_lean_bonus(
    env,
    low_height: float = 0.62,
    min_speed: float = 0.9,
    min_pitch: float = math.radians(3.0),
    max_pitch: float = math.radians(20.0),
    max_roll: float = math.radians(18.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward low running posture only when it looks like fast forward lean, not collapse."""
    asset = env.scene[asset_cfg.name]
    speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    height = asset.data.root_pos_w[:, 2]
    pitch = base_pitch_rad(env, asset_cfg)
    roll = torch.abs(base_roll_rad(env, asset_cfg))
    low_gate = torch.clamp((low_height - height) / 0.10, min=0.0, max=1.0)
    speed_gate = torch.clamp((speed - min_speed) / 0.5, min=0.0, max=1.0)
    pitch_gate = ((pitch >= min_pitch) & (pitch <= max_pitch)).float()
    roll_gate = (roll <= max_roll).float()
    return low_gate * speed_gate * pitch_gate * roll_gate

def base_pitch_rad(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return XYZ Euler pitch in radians from the wxyz root quaternion.

    Positive pitch is nose-down / forward lean for the G1 root frame used here.
    """
    asset = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinp = 2.0 * (w * y - z * x)
    return torch.asin(torch.clamp(sinp, -1.0, 1.0))


def target_forward_lean_exp(
    env,
    target_pitch: float,
    std: float,
    speed_gate_min: float = 0.35,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward a bounded forward-lean target mainly while the robot is moving forward."""
    asset = env.scene[asset_cfg.name]
    pitch = base_pitch_rad(env, asset_cfg)
    forward_speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * torch.exp(-torch.square((pitch - target_pitch) / std))


def dynamic_forward_lean_target(
    forward_speed: torch.Tensor,
    pitch_per_mps: float = math.radians(6.0),
    max_pitch: float = math.radians(10.0),
    speed_gate_min: float = 0.4,
) -> torch.Tensor:
    """Velocity-dependent forward-lean target, disabled below the running-speed gate."""
    target = torch.clamp(pitch_per_mps * torch.clamp(forward_speed, min=0.0), min=0.0, max=max_pitch)
    return torch.where(forward_speed >= speed_gate_min, target, torch.zeros_like(target))


def dynamic_forward_lean_exp(
    env,
    pitch_per_mps: float = math.radians(6.0),
    max_pitch: float = math.radians(10.0),
    std: float = math.radians(5.0),
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward matching a forward-lean target that increases only with forward running speed."""
    asset = env.scene[asset_cfg.name]
    pitch = base_pitch_rad(env, asset_cfg)
    forward_speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    target = dynamic_forward_lean_target(forward_speed, pitch_per_mps, max_pitch, speed_gate_min)
    return gate * torch.exp(-torch.square((pitch - target) / std))


def pitch_upper_bound_l2(
    env, upper_pitch: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize excessive positive pitch to avoid forward-fall/skating solutions."""
    pitch = base_pitch_rad(env, asset_cfg)
    return torch.square(torch.clamp(pitch - upper_pitch, min=0.0))


def pitch_backward_bound_l2(
    env, lower_pitch: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Lightly penalize leaning backward past the lower pitch bound."""
    pitch = base_pitch_rad(env, asset_cfg)
    return torch.square(torch.clamp(lower_pitch - pitch, min=0.0))


def _foot_body_ids(robot) -> tuple[list[int], list[int]]:
    left_ids: list[int] = []
    right_ids: list[int] = []
    for idx, name in enumerate(robot.body_names):
        low = name.lower()
        if "ankle_roll_link" in low or "foot" in low or "roller" in low:
            if "left" in low:
                left_ids.append(idx)
            elif "right" in low:
                right_ids.append(idx)
    return left_ids, right_ids


def _contact_foot_force(contact_sensor, side: str, device: torch.device) -> torch.Tensor:
    ids = []
    for idx, name in enumerate(contact_sensor.body_names):
        low = name.lower()
        if side in low and ("ankle_roll_link" in low or "foot" in low or "roller" in low):
            ids.append(idx)
    if not ids:
        return torch.zeros(contact_sensor.data.net_forces_w.shape[0], device=device)
    force_norm = torch.linalg.norm(contact_sensor.data.net_forces_w[:, ids], dim=-1)
    return force_norm.sum(dim=1)


def stance_foot_offset_from_base(
    env,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return base/root x minus stance-foot x, with root used as a COM proxy."""
    robot = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    device = robot.data.root_pos_w.device
    left_body_ids, right_body_ids = _foot_body_ids(robot)
    root_x = robot.data.root_pos_w[:, 0]
    if left_body_ids:
        left_x = robot.data.body_pos_w[:, left_body_ids, 0].mean(dim=1)
    else:
        left_x = root_x
    if right_body_ids:
        right_x = robot.data.body_pos_w[:, right_body_ids, 0].mean(dim=1)
    else:
        right_x = root_x
    left_force = _contact_foot_force(contact_sensor, "left", device)
    right_force = _contact_foot_force(contact_sensor, "right", device)
    left_contact = left_force > contact_threshold
    right_contact = right_force > contact_threshold
    both = left_contact & right_contact
    single_left = left_contact & ~right_contact
    single_right = right_contact & ~left_contact
    any_contact = left_contact | right_contact
    midpoint_x = 0.5 * (left_x + right_x)
    stance_x = torch.where(single_left, left_x, torch.where(single_right, right_x, midpoint_x))
    offset = root_x - stance_x
    return offset, any_contact.float(), left_contact.float(), right_contact.float()


def foot_behind_com_reward(
    env,
    target_offset: float = 0.10,
    std: float = 0.07,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.35,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward stance roller foot being slightly behind the base/COM proxy while running."""
    robot = env.scene[asset_cfg.name]
    offset, any_contact, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    forward_speed = torch.clamp(robot.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * any_contact * torch.exp(-torch.square((offset - target_offset) / std))


def foot_ahead_of_com_l2(
    env,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.25,
    speed_gate_width: float = 0.50,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize stance foot being ahead of the base/COM proxy during forward running."""
    robot = env.scene[asset_cfg.name]
    offset, any_contact, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    forward_speed = torch.clamp(robot.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * any_contact * torch.square(torch.clamp(-offset, min=0.0))


def foot_too_far_behind_com_l2(
    env,
    max_offset: float = 0.22,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize excessive base-over-foot offset to avoid forward-fall/skating hacks."""
    offset, any_contact, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    return any_contact * torch.square(torch.clamp(offset - max_offset, min=0.0))


def no_foot_contact_l1(
    env,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.35,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize no-foot-contact frames while moving forward, without forbidding flight entirely."""
    robot = env.scene[asset_cfg.name]
    _, any_contact, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    forward_speed = torch.clamp(robot.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * (1.0 - any_contact)


def base_roll_rad(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Return XYZ Euler roll in radians from the wxyz root quaternion."""
    asset = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    return torch.atan2(sinr_cosp, cosr_cosp)


def roll_upper_bound_l2(
    env, upper_roll: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize excessive absolute roll while leaving small running roll free."""
    roll = torch.abs(base_roll_rad(env, asset_cfg))
    return torch.square(torch.clamp(roll - upper_roll, min=0.0))


def stance_foot_kinematics_from_base(
    env,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return stance foot offset and velocity with root/base used as a COM proxy.

    offset = root_x - stance_foot_x, so positive means the stance roller foot is behind the base.
    stance_foot_vel_x is selected from the contacting foot, or midpoint when both/no feet contact.
    """
    robot = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    device = robot.data.root_pos_w.device
    left_body_ids, right_body_ids = _foot_body_ids(robot)
    root_x = robot.data.root_pos_w[:, 0]
    root_vel_x = robot.data.root_lin_vel_w[:, 0]
    if left_body_ids:
        left_x = robot.data.body_pos_w[:, left_body_ids, 0].mean(dim=1)
        left_vel_x = robot.data.body_lin_vel_w[:, left_body_ids, 0].mean(dim=1)
    else:
        left_x = root_x
        left_vel_x = root_vel_x
    if right_body_ids:
        right_x = robot.data.body_pos_w[:, right_body_ids, 0].mean(dim=1)
        right_vel_x = robot.data.body_lin_vel_w[:, right_body_ids, 0].mean(dim=1)
    else:
        right_x = root_x
        right_vel_x = root_vel_x
    left_force = _contact_foot_force(contact_sensor, "left", device)
    right_force = _contact_foot_force(contact_sensor, "right", device)
    left_contact = left_force > contact_threshold
    right_contact = right_force > contact_threshold
    single_left = left_contact & ~right_contact
    single_right = right_contact & ~left_contact
    any_contact = left_contact | right_contact
    midpoint_x = 0.5 * (left_x + right_x)
    midpoint_vel_x = 0.5 * (left_vel_x + right_vel_x)
    stance_x = torch.where(single_left, left_x, torch.where(single_right, right_x, midpoint_x))
    stance_vel_x = torch.where(single_left, left_vel_x, torch.where(single_right, right_vel_x, midpoint_vel_x))
    offset = root_x - stance_x
    return offset, any_contact.float(), stance_vel_x, root_vel_x, left_contact.float(), right_contact.float()


def good_foot_behind_com_reward(
    env,
    target_offset: float = 0.10,
    std: float = 0.055,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.30,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward contact frames where the stance roller foot is in a useful behind-COM band."""
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    behind_gate = torch.clamp((offset - 0.03) / 0.05, min=0.0, max=1.0)
    return any_contact * speed_gate * behind_gate * torch.exp(-torch.square((offset - target_offset) / std))


def rear_stance_band_reward(
    env,
    min_offset: float = 0.05,
    max_offset: float = 0.25,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward stance contact behind the base/COM proxy inside the useful propulsion band."""
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    lower_gate = torch.clamp((offset - min_offset) / 0.05, min=0.0, max=1.0)
    upper_gate = torch.clamp((max_offset - offset) / 0.05, min=0.0, max=1.0)
    return any_contact * speed_gate * lower_gate * upper_gate


def propulsion_phase_reward(
    env,
    target_offset: float = 0.10,
    offset_std: float = 0.075,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.30,
    speed_gate_width: float = 0.45,
    relative_speed_scale: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward stance phase where foot contact is behind COM and lags root velocity.

    The velocity term uses root_vel_x - stance_foot_vel_x as a proxy for the stance foot
    pushing backward relative to the moving base/world trajectory.
    """
    offset, any_contact, stance_vel_x, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    behind_gate = torch.clamp((offset - 0.03) / 0.07, min=0.0, max=1.0)
    offset_shape = torch.exp(-torch.square((offset - target_offset) / offset_std))
    relative_push = torch.clamp(root_vel_x - stance_vel_x, min=0.0)
    push_gate = torch.clamp(relative_push / max(relative_speed_scale, 1.0e-6), min=0.0, max=1.0)
    return any_contact * speed_gate * behind_gate * offset_shape * push_gate


def dynamic_propulsion_reward(
    env,
    min_offset: float = 0.05,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    relative_speed_scale: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward stance feet that trail the moving base while behind COM during forward running."""
    offset, any_contact, stance_vel_x, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    behind_gate = torch.clamp((offset - min_offset) / 0.08, min=0.0, max=1.0)
    relative_push = torch.clamp(root_vel_x - stance_vel_x, min=0.0)
    push_gate = torch.clamp(relative_push / max(relative_speed_scale, 1.0e-6), min=0.0, max=1.0)
    speed_scale = torch.clamp(forward_speed / 1.2, min=0.0, max=1.5)
    return any_contact * speed_gate * behind_gate * push_gate * speed_scale


def braking_foot_ahead_penalty_l2(
    env,
    margin: float = 0.02,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.25,
    speed_gate_width: float = 0.50,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize stance contacts at or ahead of COM/base while the root is moving forward."""
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return any_contact * speed_gate * torch.square(torch.clamp(margin - offset, min=0.0))


def forward_progress_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Reward per-step world-frame forward displacement via velocity times env step dt."""
    asset = env.scene[asset_cfg.name]
    dt = getattr(env, "step_dt", None)
    if dt is None:
        dt = getattr(env, "physics_dt", 1.0 / 60.0)
    return torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0) * float(dt)


def rear_foot_push_duration_reward(
    env,
    min_offset: float = 0.06,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.70,
    relative_speed_scale: float = 1.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward sustained-looking rear stance frames where the stance foot trails the fast base."""
    offset, any_contact, stance_vel_x, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    speed_gate = torch.clamp((root_vel_x - speed_gate_min) / 0.45, min=0.0, max=1.0)
    rear_gate = torch.clamp((offset - min_offset) / 0.08, min=0.0, max=1.0)
    slow_foot_gate = torch.clamp((root_vel_x - stance_vel_x) / max(relative_speed_scale, 1.0e-6), min=0.0, max=1.0)
    return any_contact * speed_gate * rear_gate * slow_foot_gate


def positive_acceleration_during_rear_stance_reward(
    env,
    min_offset: float = 0.05,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.50,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward forward acceleration only while a rear stance foot is plausibly pushing."""
    robot = env.scene[asset_cfg.name]
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    root_acc = getattr(robot.data, "root_lin_acc_w", None)
    if root_acc is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    speed_gate = torch.clamp((root_vel_x - speed_gate_min) / 0.45, min=0.0, max=1.0)
    rear_gate = torch.clamp((offset - min_offset) / 0.08, min=0.0, max=1.0)
    accel_gate = torch.clamp(root_acc[:, 0] / 2.0, min=0.0, max=1.0)
    return any_contact * speed_gate * rear_gate * accel_gate


def braking_ratio_penalty_l2(
    env,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.50,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize contact frames where the stance foot is in front of COM at running speed."""
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    speed_gate = torch.clamp((root_vel_x - speed_gate_min) / 0.45, min=0.0, max=1.0)
    return any_contact * speed_gate * torch.square(torch.clamp(-offset, min=0.0))


def stride_frequency_reward(
    env,
    speed_gate_min: float = 0.70,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Weakly reward active swing-leg fore-aft motion at speed without forcing frantic cadence."""
    robot = env.scene[asset_cfg.name]
    left_pos, right_pos, _, _, left_contact, right_contact = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    left_ids, right_ids = _foot_body_ids(robot)
    if left_ids:
        left_vel_x = robot.data.body_lin_vel_w[:, left_ids, 0].mean(dim=1)
    else:
        left_vel_x = robot.data.root_lin_vel_w[:, 0]
    if right_ids:
        right_vel_x = robot.data.body_lin_vel_w[:, right_ids, 0].mean(dim=1)
    else:
        right_vel_x = robot.data.root_lin_vel_w[:, 0]
    swing_activity = (1.0 - left_contact) * torch.abs(left_vel_x - robot.data.root_lin_vel_w[:, 0])
    swing_activity = swing_activity + (1.0 - right_contact) * torch.abs(right_vel_x - robot.data.root_lin_vel_w[:, 0])
    foot_span = torch.clamp(torch.abs(left_pos[:, 0] - right_pos[:, 0]) / 0.45, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - speed_gate_min) / 0.45, min=0.0, max=1.0)
    return speed_gate * foot_span * torch.clamp(swing_activity / 1.5, min=0.0, max=1.0)



def foot_pair_kinematics(
    env,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return left/right foot positions, y-velocities, and contact masks."""
    robot = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[contact_sensor_cfg.name]
    device = robot.data.root_pos_w.device
    left_body_ids, right_body_ids = _foot_body_ids(robot)
    root_pos = robot.data.root_pos_w
    if left_body_ids:
        left_pos = robot.data.body_pos_w[:, left_body_ids].mean(dim=1)
        left_vel_y = robot.data.body_lin_vel_w[:, left_body_ids, 1].mean(dim=1)
    else:
        left_pos = root_pos
        left_vel_y = robot.data.root_lin_vel_w[:, 1]
    if right_body_ids:
        right_pos = robot.data.body_pos_w[:, right_body_ids].mean(dim=1)
        right_vel_y = robot.data.body_lin_vel_w[:, right_body_ids, 1].mean(dim=1)
    else:
        right_pos = root_pos
        right_vel_y = robot.data.root_lin_vel_w[:, 1]
    left_contact = (_contact_foot_force(contact_sensor, "left", device) > contact_threshold).float()
    right_contact = (_contact_foot_force(contact_sensor, "right", device) > contact_threshold).float()
    return left_pos, right_pos, left_vel_y, right_vel_y, left_contact, right_contact


def stance_width_target_reward(
    env,
    target_width: float = 0.22,
    std: float = 0.08,
    speed_gate_min: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward a useful sprint stance width while the robot is moving forward."""
    robot = env.scene[asset_cfg.name]
    left_pos, right_pos, _, _, left_contact, right_contact = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    width = left_pos[:, 1] - right_pos[:, 1]
    contact_gate = torch.clamp(left_contact + right_contact, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - speed_gate_min) / 0.45, min=0.0, max=1.0)
    return speed_gate * contact_gate * torch.exp(-torch.square((width - target_width) / max(std, 1.0e-6)))


def foot_crossing_l2(
    env,
    margin: float = 0.03,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize left/right roller feet crossing the body centerline order."""
    left_pos, right_pos, _, _, _, _ = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    width = left_pos[:, 1] - right_pos[:, 1]
    return torch.square(torch.clamp(margin - width, min=0.0))


def excessive_lateral_foot_motion_l2(
    env,
    speed_gate_min: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Penalize lateral foot motion so swing/stance travel stays aligned with +x."""
    robot = env.scene[asset_cfg.name]
    _, _, left_vel_y, right_vel_y, _, _ = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - speed_gate_min) / 0.45, min=0.0, max=1.0)
    return speed_gate * 0.5 * (torch.square(left_vel_y) + torch.square(right_vel_y))


def knee_inward_l2(env, margin: float = 0.02, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize knees collapsing toward the centerline during running."""
    robot = env.scene[asset_cfg.name]
    device = robot.data.root_pos_w.device
    left_knees = _ids_with_tokens(robot.body_names, "left", "knee")
    right_knees = _ids_with_tokens(robot.body_names, "right", "knee")
    left_feet, right_feet = _foot_body_ids(robot)
    penalty = torch.zeros(robot.data.root_pos_w.shape[0], device=device)
    if left_knees and left_feet:
        left_knee_y = robot.data.body_pos_w[:, left_knees, 1].mean(dim=1)
        left_foot_y = robot.data.body_pos_w[:, left_feet, 1].mean(dim=1)
        penalty = penalty + torch.square(torch.clamp(left_foot_y - left_knee_y + margin, min=0.0))
    if right_knees and right_feet:
        right_knee_y = robot.data.body_pos_w[:, right_knees, 1].mean(dim=1)
        right_foot_y = robot.data.body_pos_w[:, right_feet, 1].mean(dim=1)
        penalty = penalty + torch.square(torch.clamp(right_knee_y - right_foot_y + margin, min=0.0))
    return penalty


def swing_foot_forward_reach_reward(
    env,
    min_reach: float = 0.08,
    max_reach: float = 0.34,
    speed_gate_min: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward the non-contact swing foot reaching forward to set the next support point."""
    robot = env.scene[asset_cfg.name]
    left_pos, right_pos, _, _, left_contact, right_contact = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    root_x = robot.data.root_pos_w[:, 0]
    left_reach = left_pos[:, 0] - root_x
    right_reach = right_pos[:, 0] - root_x
    left_swing = (1.0 - left_contact) * right_contact
    right_swing = (1.0 - right_contact) * left_contact
    reach = torch.where(left_swing > 0.5, left_reach, torch.where(right_swing > 0.5, right_reach, torch.maximum(left_reach, right_reach)))
    lower = torch.clamp((reach - min_reach) / 0.08, min=0.0, max=1.0)
    upper = torch.clamp((max_reach - reach) / 0.10, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - speed_gate_min) / 0.50, min=0.0, max=1.0)
    return speed_gate * lower * upper


def stride_length_reward(
    env,
    target_length: float = 0.42,
    std: float = 0.16,
    speed_gate_min: float = 0.7,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
) -> torch.Tensor:
    """Reward larger but bounded fore-aft separation between the roller feet at speed."""
    robot = env.scene[asset_cfg.name]
    left_pos, right_pos, _, _, left_contact, right_contact = foot_pair_kinematics(env, 1.0, asset_cfg, contact_sensor_cfg)
    length = torch.abs(left_pos[:, 0] - right_pos[:, 0])
    contact_gate = torch.clamp(left_contact + right_contact, min=0.0, max=1.0)
    speed_gate = torch.clamp((robot.data.root_lin_vel_w[:, 0] - speed_gate_min) / 0.50, min=0.0, max=1.0)
    return speed_gate * contact_gate * torch.exp(-torch.square((length - target_length) / max(std, 1.0e-6)))


def bad_low_collapse_l2(
    env,
    low_height: float = 0.58,
    min_speed: float = 0.7,
    max_pitch: float = math.radians(24.0),
    max_roll: float = math.radians(20.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize low posture only when it combines with slow speed or unstable tilt."""
    robot = env.scene[asset_cfg.name]
    low_gate = torch.clamp((low_height - robot.data.root_pos_w[:, 2]) / 0.12, min=0.0, max=1.0)
    speed = robot.data.root_lin_vel_w[:, 0]
    slow_gate = torch.clamp((min_speed - speed) / max(min_speed, 1.0e-6), min=0.0, max=1.0)
    pitch_excess = torch.clamp(torch.abs(base_pitch_rad(env, asset_cfg)) - max_pitch, min=0.0) / max(max_pitch, 1.0e-6)
    roll_excess = torch.clamp(torch.abs(base_roll_rad(env, asset_cfg)) - max_roll, min=0.0) / max(max_roll, 1.0e-6)
    return low_gate * (slow_gate + torch.square(pitch_excess) + torch.square(roll_excess))


def _apply_fixed_roller_velocity_tuning(env_cfg) -> None:
    """Apply conservative fixed-roller-foot tuning on top of standard G1 Flat."""
    env_cfg.scene.robot = G1_FIXED_ROLLER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Keep the standard observations/actions; tune only penalties, contacts, commands, and resets.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.5)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (-0.2, 0.2)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)

    # Standing-stability biased rewards for the early smoke-training phase.
    env_cfg.rewards.flat_orientation_l2.weight = -3.0
    env_cfg.rewards.base_height_l2 = RewTerm(
        func=base_mdp.base_height_l2,
        weight=-8.0,
        params={"target_height": 0.70, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_drift_l2 = RewTerm(
        func=pitch_drift_l2,
        weight=-4.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.joint_vel_l2 = RewTerm(
        func=base_mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"])},
    )
    env_cfg.rewards.dof_torques_l2.weight = -4.0e-6
    env_cfg.rewards.dof_torques_l2.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=[".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"]
    )
    env_cfg.rewards.feet_slide.weight = -0.25
    env_cfg.rewards.feet_slide.params["sensor_cfg"].body_names = ".*_ankle_roll_link"
    env_cfg.rewards.feet_slide.params["asset_cfg"].body_names = ".*_ankle_roll_link"
    env_cfg.rewards.feet_air_time.weight = 0.25
    env_cfg.rewards.feet_air_time.params["threshold"] = 0.30
    env_cfg.rewards.feet_air_time.params["sensor_cfg"].body_names = ".*_ankle_roll_link"
    env_cfg.rewards.undesired_contacts = RewTerm(
        func=base_mdp.illegal_contact,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    "pelvis",
                    "pelvis_contour_link",
                    "torso_link",
                    "head_link",
                    ".*_shoulder_.*",
                    ".*_elbow_.*",
                    ".*_palm_link",
                    ".*_knee_link",
                ],
            ),
            "threshold": 1.0,
        },
    )

    # Early smoke stage: avoid reset randomization that can immediately push the narrow roller support polygon over.
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (0.0, 0.0),
        "roll": (0.0, 0.0),
        "pitch": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    env_cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    env_cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    env_cfg.events.base_external_force_torque = None
    env_cfg.events.push_robot = None

    # Terminations: legal contact is only through ankle-roll foot bodies. Keep tilt permissive for early learning.
    env_cfg.terminations.base_contact.params["sensor_cfg"].body_names = [
        "pelvis",
        "pelvis_contour_link",
        "torso_link",
        "head_link",
        ".*_shoulder_.*",
        ".*_elbow_.*",
        ".*_palm_link",
        ".*_knee_link",
    ]
    env_cfg.terminations.base_contact.params["threshold"] = 1.0
    env_cfg.terminations.low_base_height = DoneTerm(
        func=base_mdp.root_height_below_minimum,
        params={"minimum_height": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.terminations.bad_base_orientation = DoneTerm(
        func=base_mdp.bad_orientation,
        params={"limit_angle": math.radians(65.0), "asset_cfg": SceneEntityCfg("robot")},
    )


def _apply_fixed_roller_phase1_tuning(env_cfg) -> None:
    """Phase 1: low-speed standing-biased velocity tracking for fixed roller feet."""
    _apply_fixed_roller_velocity_tuning(env_cfg)

    # Keep Phase 1 short and quiet: learn not to fall before adding lateral/yaw authority.
    env_cfg.episode_length_s = 10.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.5)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Stability first. Forward tracking remains present, but posture terms dominate early learning.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.6
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.2
    env_cfg.rewards.flat_orientation_l2.weight = -6.0
    env_cfg.rewards.base_height_l2.weight = -14.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.70
    env_cfg.rewards.pitch_drift_l2.weight = -10.0
    env_cfg.rewards.action_rate_l2.weight = -0.01
    env_cfg.rewards.joint_vel_l2.weight = -2.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -5.0e-6
    env_cfg.rewards.feet_slide.weight = -0.35
    env_cfg.rewards.undesired_contacts.weight = -5.0

    # Still permissive enough to avoid every early episode ending instantly, but cut true falls quickly.
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.43
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(70.0)


def _apply_fixed_roller_phase1_refine_tuning(env_cfg) -> None:
    """Phase 1 refinement: prioritize height and posture before speed."""
    _apply_fixed_roller_phase1_tuning(env_cfg)

    env_cfg.episode_length_s = 10.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.25)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Height/posture dominates this refinement pass. Keep forward tracking present but gentle.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.35
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    env_cfg.rewards.flat_orientation_l2.weight = -7.0
    env_cfg.rewards.base_height_l2.weight = -24.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.72
    env_cfg.rewards.pitch_drift_l2.weight = -10.0
    env_cfg.rewards.action_rate_l2.weight = -0.015
    env_cfg.rewards.joint_vel_l2.weight = -3.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -5.0e-6
    env_cfg.rewards.feet_slide.weight = -0.35
    env_cfg.rewards.undesired_contacts.weight = -5.0

    env_cfg.rewards.joint_deviation_knee = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.45,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"])},
    )
    env_cfg.rewards.joint_deviation_ankle = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.35,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.41
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(70.0)


def _apply_fixed_roller_stand_refine_tuning(
    env_cfg, *, target_height: float, knee_weight: float, ankle_weight: float
) -> None:
    """StandRefine: near-standing, tiny-forward curriculum for fixed roller feet."""
    _apply_fixed_roller_phase1_tuning(env_cfg)

    env_cfg.episode_length_s = 10.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.1)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Stand first, move later. Keep only a weak forward-tracking signal.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.15
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    env_cfg.rewards.flat_orientation_l2.weight = -8.0
    env_cfg.rewards.base_height_l2.weight = -30.0
    env_cfg.rewards.base_height_l2.params["target_height"] = target_height
    env_cfg.rewards.pitch_drift_l2.weight = -12.0
    env_cfg.rewards.action_rate_l2.weight = -0.02
    env_cfg.rewards.joint_vel_l2.weight = -4.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -5.0e-6
    env_cfg.rewards.feet_slide.weight = -0.35
    env_cfg.rewards.undesired_contacts.weight = -5.0

    env_cfg.rewards.joint_deviation_knee = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=knee_weight,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"])},
    )
    env_cfg.rewards.joint_deviation_ankle = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=ankle_weight,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.41
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(70.0)


def _apply_fixed_roller_stand_still_height_refine_tuning(
    env_cfg, *, low_base_height: float, shaping: str, posture: str, action_scale: float | None = None
) -> None:
    """StandStillHeightRefine: prevent low crouch/collapse while keeping zero-command standing."""
    _apply_fixed_roller_stand_still_tuning(env_cfg)

    if action_scale is not None:
        env_cfg.actions.joint_pos.scale = action_scale

    # Keep zero-command standing and preserve the orientation improvements from StandStill.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.0
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    env_cfg.rewards.flat_orientation_l2.weight = -10.0
    env_cfg.rewards.pitch_drift_l2.weight = -14.0

    # Height shaping: L2 target plus hinge penalties below progressively unsafe heights.
    env_cfg.rewards.base_height_l2.weight = -42.0 if shaping == "medium" else -48.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.70
    if shaping == "medium":
        env_cfg.rewards.height_below_0p65 = RewTerm(
            func=root_height_below_l2,
            weight=-70.0,
            params={"threshold": 0.65, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_below_0p60 = RewTerm(
            func=root_height_below_l2,
            weight=-160.0,
            params={"threshold": 0.60, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_below_0p55 = RewTerm(
            func=root_height_below_l2,
            weight=-360.0,
            params={"threshold": 0.55, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_survival_0p62 = RewTerm(
            func=root_height_above_bonus,
            weight=0.35,
            params={"threshold": 0.62, "asset_cfg": SceneEntityCfg("robot")},
        )
    else:
        env_cfg.rewards.height_below_0p65 = RewTerm(
            func=root_height_below_l2,
            weight=-110.0,
            params={"threshold": 0.65, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_below_0p60 = RewTerm(
            func=root_height_below_l2,
            weight=-260.0,
            params={"threshold": 0.60, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_below_0p55 = RewTerm(
            func=root_height_below_l2,
            weight=-560.0,
            params={"threshold": 0.55, "asset_cfg": SceneEntityCfg("robot")},
        )
        env_cfg.rewards.height_survival_0p62 = RewTerm(
            func=root_height_above_bonus,
            weight=0.50,
            params={"threshold": 0.62, "asset_cfg": SceneEntityCfg("robot")},
        )

    knee_weight = -0.75 if posture == "medium" else -1.05
    ankle_weight = -0.45 if posture == "medium" else -0.60
    env_cfg.rewards.joint_deviation_knee = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=knee_weight,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"])},
    )
    env_cfg.rewards.joint_deviation_ankle = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=ankle_weight,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    env_cfg.rewards.action_rate_l2.weight = -0.025
    env_cfg.rewards.joint_vel_l2.weight = -5.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -5.0e-6
    env_cfg.rewards.feet_slide.weight = -0.4
    env_cfg.rewards.undesired_contacts.weight = -5.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = low_base_height
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(65.0)


def _apply_fixed_roller_stand_still_tuning(env_cfg) -> None:
    """StandStill: zero-command posture/height stabilization for fixed roller feet."""
    _apply_fixed_roller_phase1_tuning(env_cfg)

    env_cfg.episode_length_s = 10.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (10.0, 10.0)

    # Remove speed-chasing pressure; reward stillness, height, and orientation.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 0.0
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    env_cfg.rewards.lin_vel_z_l2.weight = -0.3
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.12
    env_cfg.rewards.flat_orientation_l2.weight = -10.0
    env_cfg.rewards.base_height_l2.weight = -36.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.70
    env_cfg.rewards.pitch_drift_l2.weight = -14.0
    env_cfg.rewards.action_rate_l2.weight = -0.025
    env_cfg.rewards.joint_vel_l2.weight = -5.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -5.0e-6
    env_cfg.rewards.feet_slide.weight = -0.4
    env_cfg.rewards.undesired_contacts.weight = -5.0
    env_cfg.rewards.feet_air_time.weight = 0.0

    env_cfg.rewards.joint_deviation_knee = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.60,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"])},
    )
    env_cfg.rewards.joint_deviation_ankle = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.45,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.40
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(65.0)


def _apply_fixed_roller_full_walk_tuning(env_cfg) -> None:
    """FullWalk: forward locomotion task for fixed rubber roller feet."""
    _apply_fixed_roller_velocity_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.2, 1.0)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.3, 0.3)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (4.0, 8.0)

    # Make forward progress the main objective so crouching in place is unattractive.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.0
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.35
    env_cfg.rewards.forward_velocity_bonus = RewTerm(
        func=forward_velocity_bonus,
        weight=1.4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # Preserve enough height/posture pressure to avoid low posture velocity hacks.
    env_cfg.rewards.base_height_l2.weight = -22.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.70
    env_cfg.rewards.height_below_0p60 = RewTerm(
        func=root_height_below_l2,
        weight=-120.0,
        params={"threshold": 0.60, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p55 = RewTerm(
        func=root_height_below_l2,
        weight=-320.0,
        params={"threshold": 0.55, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p50 = RewTerm(
        func=root_height_below_l2,
        weight=-650.0,
        params={"threshold": 0.50, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62 = RewTerm(
        func=root_height_above_bonus,
        weight=0.35,
        params={"threshold": 0.62, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Dynamic walking needs motion; keep regularizers below StandStill strength.
    env_cfg.rewards.flat_orientation_l2.weight = -5.0
    env_cfg.rewards.pitch_drift_l2.weight = -7.0
    env_cfg.rewards.lin_vel_z_l2.weight = -0.18
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.08
    env_cfg.rewards.action_rate_l2.weight = -0.008
    env_cfg.rewards.joint_vel_l2.weight = -1.5e-4
    env_cfg.rewards.dof_torques_l2.weight = -3.0e-6
    env_cfg.rewards.feet_slide.weight = -0.18
    env_cfg.rewards.feet_air_time.weight = 0.15
    env_cfg.rewards.undesired_contacts.weight = -8.0

    # Allow hip/knee/ankle use, but discourage knee collapse and extreme ankle posture.
    env_cfg.rewards.joint_deviation_knee = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_knee_joint"])},
    )
    env_cfg.rewards.joint_deviation_ankle = RewTerm(
        func=base_mdp.joint_deviation_l1,
        weight=-0.18,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_ankle_pitch_joint", ".*_ankle_roll_joint"])},
    )

    # Walking can pitch/roll a little, but low collapse and non-foot contacts should reset quickly.
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.45
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)



def _apply_fixed_roller_full_walk_actuator_tuning(env_cfg) -> None:
    """FullWalk D variant: moderate action scale and ankle authority increase."""
    _apply_fixed_roller_full_walk_tuning(env_cfg)

    env_cfg.scene.robot = G1_FIXED_ROLLER_ACTUATOR_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.15, 0.8)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)

    # Variant D: more target authority, weaker regularization, moderate ankle PD/effort via robot cfg.
    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.action_rate_l2.weight = -0.005
    env_cfg.rewards.joint_vel_l2.weight = -1.0e-4
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6
    env_cfg.rewards.joint_deviation_hip.weight = -0.06
    env_cfg.rewards.joint_deviation_knee.weight = -0.14
    env_cfg.rewards.joint_deviation_ankle.weight = -0.10

    # Keep the anti-crouch terms active; slightly earlier termination than FullWalk.
    env_cfg.rewards.forward_velocity_bonus.weight = 1.6
    env_cfg.rewards.height_below_0p60.weight = -150.0
    env_cfg.rewards.height_below_0p55.weight = -380.0
    env_cfg.rewards.height_below_0p50.weight = -760.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.48
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)


def _apply_fixed_roller_full_walk_actuator_curriculum_tuning(env_cfg) -> None:
    """FullWalkActuator curriculum: keep D authority while tightening low-posture shaping."""
    _apply_fixed_roller_full_walk_actuator_tuning(env_cfg)

    # Lower command range to preserve the promising D-variant motion without forcing early over-speed.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.10, 0.60)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.15, 0.15)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Keep D's actuator/action authority; strengthen height survival without freezing the legs.
    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.0
    env_cfg.rewards.forward_velocity_bonus.weight = 1.6
    env_cfg.rewards.base_height_l2.weight = -30.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.70
    env_cfg.rewards.flat_orientation_l2.weight = -5.0
    env_cfg.rewards.pitch_drift_l2.weight = -7.0

    env_cfg.rewards.height_survival_0p62.params["threshold"] = 0.60
    env_cfg.rewards.height_survival_0p62.weight = 0.65
    env_cfg.rewards.height_below_0p60.weight = -180.0
    env_cfg.rewards.height_below_0p58 = RewTerm(
        func=root_height_below_l2,
        weight=-260.0,
        params={"threshold": 0.58, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p55.weight = -450.0
    env_cfg.rewards.height_below_0p52 = RewTerm(
        func=root_height_below_l2,
        weight=-720.0,
        params={"threshold": 0.52, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p50.weight = -900.0

    # Preserve movement room from D, but make the crouch reset gate explicit for this curriculum.
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.48
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)


def _apply_fixed_roller_distance_speed_curriculum_tuning(env_cfg) -> None:
    """Stage 1 distance/speed curriculum: resume from the good long-run gait and gently extend speed."""
    _apply_fixed_roller_full_walk_actuator_curriculum_tuning(env_cfg)

    # Stage 1: modestly widen the successful FullWalkActuatorCurriculum command range.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.20, 0.80)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.10, 0.10)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Strengthen forward progress slightly while preserving the existing actuator and survival gates.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.2
    env_cfg.rewards.forward_velocity_bonus.weight = 1.8



def _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg) -> None:
    """Stage 2 distance/speed curriculum: widen speed range without adding forward-lean reward."""
    _apply_fixed_roller_distance_speed_curriculum_tuning(env_cfg)

    # Stage 2: increase commanded forward-speed range while keeping yaw modest and no reverse commands.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.40, 1.20)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.10, 0.10)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    # Mainline Stage 2: no strong forward-lean reward. Keep survival/contact/slide gates from Stage 1.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.4
    env_cfg.rewards.forward_velocity_bonus.weight = 2.0


def _apply_fixed_roller_dynamic_forward_propulsion_tuning(env_cfg) -> None:
    """Dynamic forward-lean and rear-foot propulsion task without static pose bias."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.20)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0

    # Preserve the successful actuator/action setup from Stage1/Stage2.
    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.45
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.35
    env_cfg.rewards.forward_velocity_bonus.weight = 2.05
    env_cfg.rewards.forward_progress = RewTerm(
        func=forward_progress_reward,
        weight=18.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # Do not force a static lean. Only reward the speed-dependent target after the gait is moving.
    env_cfg.rewards.flat_orientation_l2.weight = -5.6
    env_cfg.rewards.pitch_drift_l2.weight = -1.2
    env_cfg.rewards.dynamic_forward_lean = RewTerm(
        func=dynamic_forward_lean_exp,
        weight=0.42,
        params={
            "pitch_per_mps": math.radians(6.0),
            "max_pitch": math.radians(10.0),
            "std": math.radians(5.0),
            "speed_gate_min": 0.4,
            "speed_gate_width": 0.35,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=-34.0,
        params={"upper_pitch": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-8.0,
        params={"lower_pitch": math.radians(-5.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.roll_upper_bound = RewTerm(
        func=roll_upper_bound_l2,
        weight=-22.0,
        params={"upper_roll": math.radians(15.0), "asset_cfg": SceneEntityCfg("robot")},
    )

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.rear_stance_reward = RewTerm(
        func=rear_stance_band_reward,
        weight=2.4,
        params={
            "min_offset": 0.05,
            "max_offset": 0.25,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.4,
            "speed_gate_width": 0.35,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.propulsion_reward = RewTerm(
        func=dynamic_propulsion_reward,
        weight=2.0,
        params={
            "min_offset": 0.05,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.4,
            "speed_gate_width": 0.35,
            "relative_speed_scale": 1.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.braking_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=-42.0,
        params={
            "margin": 0.0,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.4,
            "speed_gate_width": 0.35,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty = RewTerm(
        func=foot_too_far_behind_com_l2,
        weight=-20.0,
        params={
            "max_offset": 0.28,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.no_foot_contact_penalty = RewTerm(
        func=no_foot_contact_l1,
        weight=-0.06,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.4,
            "speed_gate_width": 0.35,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )

    # Keep Stage2 survival/contact guards and slip penalties; tighten fall guards only against true collapse.
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.14
    env_cfg.rewards.feet_slide.weight = -0.18
    env_cfg.rewards.feet_air_time.weight = 0.08
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6
    env_cfg.rewards.undesired_contacts.weight = -8.0
    env_cfg.rewards.height_survival_0p62.weight = 0.65
    env_cfg.rewards.height_below_0p60.weight = -180.0
    env_cfg.rewards.height_below_0p58.weight = -320.0
    env_cfg.rewards.height_below_0p55.weight = -700.0
    env_cfg.rewards.height_below_0p52.weight = -760.0
    env_cfg.rewards.height_below_0p50.weight = -950.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.48
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)


def _apply_fixed_roller_distance_endurance_tuning(env_cfg) -> None:
    """Distance endurance continuation from DynamicForwardPropulsion without static pose bias."""
    _apply_fixed_roller_dynamic_forward_propulsion_tuning(env_cfg)

    # Endurance pass: keep the dynamic-propulsion gait but bias sampling toward sustainable speed.
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.05)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.06, 0.06)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0

    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.55
    env_cfg.rewards.forward_velocity_bonus.weight = 2.0
    env_cfg.rewards.forward_progress.weight = 20.0
    env_cfg.rewards.dynamic_forward_lean.weight = 0.35
    env_cfg.rewards.pitch_upper_bound.weight = -38.0
    env_cfg.rewards.roll_upper_bound.weight = -26.0
    env_cfg.rewards.braking_penalty.weight = -46.0
    env_cfg.rewards.rear_stance_reward.weight = 2.1
    env_cfg.rewards.propulsion_reward.weight = 1.8
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08
    env_cfg.rewards.feet_slide.weight = -0.22
    env_cfg.rewards.action_rate_l2.weight = -0.007
    env_cfg.rewards.dof_torques_l2.weight = -3.0e-6

    env_cfg.rewards.height_survival_0p62.weight = 0.75
    env_cfg.rewards.height_below_0p60.weight = -220.0
    env_cfg.rewards.height_below_0p58.weight = -360.0
    env_cfg.rewards.height_below_0p55.weight = -760.0
    env_cfg.rewards.height_below_0p52.weight = -820.0
    env_cfg.rewards.height_below_0p50.weight = -1000.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.48
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)



def _apply_fixed_roller_fast_distance_reach_tuning(env_cfg) -> None:
    """Fast distance-reach continuation from DistanceEndurance without static pose bias."""
    _apply_fixed_roller_distance_endurance_tuning(env_cfg)

    # Speed-reach pass: keep clean rear-foot propulsion, raise the requested forward band,
    # and add straightness/yaw discipline for long target runs.
    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.50, 1.20)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.04, 0.04)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0

    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.65
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.34
    env_cfg.rewards.forward_velocity_bonus.weight = 2.05
    env_cfg.rewards.fast_forward_velocity_bonus = RewTerm(
        func=fast_forward_velocity_bonus,
        weight=0.45,
        params={"target_speed": 1.20, "speed_cap": 1.6, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.forward_progress.weight = 22.0

    env_cfg.rewards.dynamic_forward_lean.weight = 0.32
    env_cfg.rewards.dynamic_forward_lean.params["pitch_per_mps"] = math.radians(6.0)
    env_cfg.rewards.dynamic_forward_lean.params["max_pitch"] = math.radians(11.0)
    env_cfg.rewards.good_low_forward_lean = RewTerm(
        func=good_low_forward_lean_bonus,
        weight=0.12,
        params={
            "low_height": 0.60,
            "min_speed": 0.9,
            "min_pitch": math.radians(3.0),
            "max_pitch": math.radians(20.0),
            "max_roll": math.radians(18.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound.weight = -46.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(20.0)
    env_cfg.rewards.pitch_backward_bound.weight = -10.0
    env_cfg.rewards.roll_upper_bound.weight = -34.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(18.0)

    env_cfg.rewards.rear_stance_reward.weight = 2.25
    env_cfg.rewards.propulsion_reward.weight = 2.10
    env_cfg.rewards.braking_penalty.weight = -50.0
    env_cfg.rewards.foot_too_far_behind_com_penalty.weight = -22.0
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08

    env_cfg.rewards.lateral_velocity_penalty = RewTerm(
        func=lateral_velocity_l2,
        weight=-0.18,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_drift_penalty = RewTerm(
        func=lateral_drift_l2,
        weight=-0.0025,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.yaw_rate_penalty = RewTerm(
        func=yaw_rate_l2,
        weight=-0.045,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.feet_slide.weight = -0.24
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -3.0e-6
    env_cfg.rewards.undesired_contacts.weight = -10.0

    # Low base height is only discouraged as collapse; fast clean forward lean is allowed/rewarded above.
    env_cfg.rewards.height_survival_0p62.weight = 0.70
    env_cfg.rewards.height_below_0p60.weight = -120.0
    env_cfg.rewards.height_below_0p58.weight = -190.0
    env_cfg.rewards.height_below_0p55.weight = -620.0
    env_cfg.rewards.height_below_0p52.weight = -820.0
    env_cfg.rewards.height_below_0p50.weight = -1000.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)



def _apply_fixed_roller_fast_sprint_v2_tuning(env_cfg) -> None:
    """FastSprintV2: prioritize 100m speed while keeping compact contact/arm safety guards."""
    _apply_fixed_roller_fast_distance_reach_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.80, 1.60)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.03, 0.03)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    env_cfg.actions.joint_pos.scale = 0.63
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.90
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.34
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.14
    env_cfg.rewards.forward_velocity_bonus.weight = 2.55
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.72
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.45
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 2.05
    env_cfg.rewards.forward_progress.weight = 28.0

    # Gentle lane discipline only; the previous StraightLineGate penalties collapsed forward running.
    env_cfg.rewards.lateral_velocity_penalty.weight = -0.26
    env_cfg.rewards.lateral_drift_penalty.weight = -0.004
    env_cfg.rewards.yaw_rate_penalty.weight = -0.055
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.36,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.heading_alignment = RewTerm(
        func=heading_alignment_reward,
        weight=0.28,
        params={"std": math.radians(10.0), "speed_gate_min": 0.75, "speed_gate_width": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.18,
        params={"lateral_ratio_std": 0.045, "speed_gate_min": 0.75, "speed_gate_width": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.rear_stance_reward.weight = 2.65
    env_cfg.rewards.rear_stance_reward.params["min_offset"] = 0.05
    env_cfg.rewards.rear_stance_reward.params["max_offset"] = 0.29
    env_cfg.rewards.propulsion_reward.weight = 2.65
    env_cfg.rewards.propulsion_reward.params["relative_speed_scale"] = 1.35
    env_cfg.rewards.rear_foot_push_duration_reward = RewTerm(
        func=rear_foot_push_duration_reward,
        weight=0.70,
        params={"min_offset": 0.06, "contact_threshold": 1.0, "speed_gate_min": 0.75, "relative_speed_scale": 1.20, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.positive_acceleration_during_rear_stance = RewTerm(
        func=positive_acceleration_during_rear_stance_reward,
        weight=0.24,
        params={"min_offset": 0.05, "contact_threshold": 1.0, "speed_gate_min": 0.55, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.braking_penalty.weight = -54.0
    env_cfg.rewards.braking_penalty.params["margin"] = 0.012
    env_cfg.rewards.braking_contact_penalty = RewTerm(
        func=braking_ratio_penalty_l2,
        weight=-40.0,
        params={"contact_threshold": 1.0, "speed_gate_min": 0.55, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty.weight = -22.0
    env_cfg.rewards.foot_too_far_behind_com_penalty.params["max_offset"] = 0.31
    env_cfg.rewards.excessive_front_contact_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=-26.0,
        params={"margin": -0.02, "contact_threshold": 1.0, "speed_gate_min": 0.70, "speed_gate_width": 0.45, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    # Low, fast, clean forward lean is allowed; slow collapse remains guarded.
    env_cfg.rewards.dynamic_forward_lean.weight = 0.28
    env_cfg.rewards.dynamic_forward_lean.params["pitch_per_mps"] = math.radians(5.5)
    env_cfg.rewards.dynamic_forward_lean.params["max_pitch"] = math.radians(13.0)
    env_cfg.rewards.good_low_forward_lean.weight = 0.24
    env_cfg.rewards.good_low_forward_lean.params["low_height"] = 0.60
    env_cfg.rewards.good_low_forward_lean.params["min_speed"] = 1.00
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-95.0,
        params={"low_height": 0.56, "min_speed": 0.80, "max_pitch": math.radians(25.0), "max_roll": math.radians(21.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62.weight = 0.42
    env_cfg.rewards.height_below_0p60.weight = -58.0
    env_cfg.rewards.height_below_0p58.weight = -88.0
    env_cfg.rewards.height_below_0p55.weight = -430.0
    env_cfg.rewards.height_below_0p52.weight = -700.0
    env_cfg.rewards.height_below_0p50.weight = -920.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)

    # Arm incentives stay weak; guards remain strong enough to reject tangling/contact.
    env_cfg.rewards.arm_swing_amplitude = None
    env_cfg.rewards.arm_anti_phase = None
    env_cfg.rewards.arm_compactness_reward = RewTerm(
        func=arm_compactness_reward,
        weight=0.08,
        params={"min_speed": 0.8, "max_hand_lateral": 0.40, "target_elbow_bend": 0.85, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-24.0,
        params={"center_margin": 0.04, "min_hand_separation": 0.14, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-14.0,
        params={"min_distance": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-45.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.arm_leg_rhythm_reward = RewTerm(
        func=arm_leg_rhythm_reward,
        weight=0.025,
        params={"min_speed": 0.8, "scale": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.14,
        params={
            "max_shoulder_pitch": 1.20,
            "max_shoulder_roll": 0.58,
            "max_shoulder_yaw": 0.78,
            "max_shoulder_vel": 6.0,
            "min_elbow_bend": 0.14,
            "max_elbow_bend": 1.70,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    env_cfg.rewards.stance_width_target = RewTerm(
        func=stance_width_target_reward,
        weight=0.18,
        params={"target_width": 0.23, "std": 0.11, "speed_gate_min": 0.60, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-8.0,
        params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-3.2,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_foot_motion_penalty = RewTerm(
        func=excessive_lateral_foot_motion_l2,
        weight=-0.04,
        params={"speed_gate_min": 0.60, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.swing_foot_forward_reach = RewTerm(
        func=swing_foot_forward_reach_reward,
        weight=0.32,
        params={"min_reach": 0.08, "max_reach": 0.34, "speed_gate_min": 0.80, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.stride_length = RewTerm(
        func=stride_length_reward,
        weight=0.22,
        params={"target_length": 0.42, "std": 0.18, "speed_gate_min": 0.80, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    env_cfg.rewards.pitch_upper_bound.weight = -42.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(23.0)
    env_cfg.rewards.pitch_backward_bound.weight = -11.0
    env_cfg.rewards.roll_upper_bound.weight = -34.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(20.0)
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08
    env_cfg.rewards.feet_slide.weight = -0.25
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -3.0e-6
    env_cfg.rewards.undesired_contacts.weight = -14.0

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )


def _apply_fixed_roller_fast_sprint_v2_arm_guard_tuning(env_cfg) -> None:
    """FastSprintV2ArmGuard: keep speed setup but strongly guard non-contact arm interference."""
    _apply_fixed_roller_fast_sprint_v2_tuning(env_cfg)

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.arm_compactness_reward = None
    env_cfg.rewards.arm_leg_rhythm_reward = None
    env_cfg.rewards.compact_elbow_bent_posture_reward = RewTerm(
        func=compact_elbow_bent_posture_reward,
        weight=0.06,
        params={"target_elbow_bend": 0.85, "std": 0.45, "max_hand_lateral": 0.34, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(
        func=right_arm_front_of_torso_l2,
        weight=-85.0,
        params={"front_margin": 0.035, "inward_margin": 0.015, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_cross_midline_penalty = RewTerm(
        func=arm_cross_midline_l2,
        weight=-70.0,
        params={"center_margin": 0.055, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(
        func=hand_torso_proximity_l2,
        weight=-55.0,
        params={"min_distance": 0.18, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(
        func=hand_leg_proximity_l2,
        weight=-42.0,
        params={"min_distance": 0.16, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_crossing_penalty.weight = -38.0
    env_cfg.rewards.arm_crossing_penalty.params["center_margin"] = 0.055
    env_cfg.rewards.arm_crossing_penalty.params["min_hand_separation"] = 0.18
    env_cfg.rewards.arm_leg_proximity_penalty.weight = -28.0
    env_cfg.rewards.arm_leg_proximity_penalty.params["min_distance"] = 0.14
    env_cfg.rewards.arm_ground_contact_penalty.weight = -55.0
    env_cfg.rewards.arm_excess_penalty.weight = -0.30
    env_cfg.rewards.arm_excess_penalty.params["max_shoulder_pitch"] = 1.05
    env_cfg.rewards.arm_excess_penalty.params["max_shoulder_roll"] = 0.48
    env_cfg.rewards.arm_excess_penalty.params["max_shoulder_yaw"] = 0.64
    env_cfg.rewards.arm_excess_penalty.params["max_shoulder_vel"] = 4.8
    env_cfg.rewards.arm_excess_penalty.params["min_elbow_bend"] = 0.22
    env_cfg.rewards.arm_excess_penalty.params["max_elbow_bend"] = 1.55
    env_cfg.terminations.arm_ground_contact.params["threshold"] = 1.0




def _apply_fixed_roller_cmu_phase_upper_body_tuning(env_cfg) -> None:
    """CMUPhaseUpperBody: preserve runner gait, add weak inspected upper-body CMU targets only."""
    _apply_fixed_roller_distance_endurance_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.45, 1.20)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    # Keep task reward dominant. This is not full-body imitation and does not track CMU lower body.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.70
    env_cfg.rewards.forward_velocity_bonus.weight = 2.15
    env_cfg.rewards.forward_progress.weight = 21.5
    env_cfg.rewards.rear_stance_reward.weight = 2.10
    env_cfg.rewards.propulsion_reward.weight = 1.90
    env_cfg.rewards.braking_penalty.weight = -46.0
    env_cfg.rewards.fast_forward_velocity_bonus = RewTerm(
        func=fast_forward_velocity_bonus,
        weight=0.42,
        params={"target_speed": 1.20, "speed_cap": 1.70, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Moderate straightness only; avoid StraightLineGate-style gait collapse.
    env_cfg.rewards.lateral_velocity_penalty = RewTerm(
        func=lateral_velocity_l2,
        weight=-0.12,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_drift_penalty = RewTerm(
        func=lateral_drift_l2,
        weight=-0.0015,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.yaw_rate_penalty = RewTerm(
        func=yaw_rate_l2,
        weight=-0.030,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.12,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.08,
        params={"lateral_ratio_std": 0.07, "speed_gate_min": 0.55, "speed_gate_width": 0.50, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Allow clean low forward lean; do not kill the run solely for lower posture.
    env_cfg.rewards.good_low_forward_lean = RewTerm(
        func=good_low_forward_lean_bonus,
        weight=0.18,
        params={"low_height": 0.58, "min_speed": 0.85, "max_pitch": math.radians(24.0), "max_roll": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-65.0,
        params={"low_height": 0.52, "min_speed": 0.65, "max_pitch": math.radians(25.0), "max_roll": math.radians(22.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    # Disable old lossy CMU full/rhythm terms if present. This task uses inspected upper-body targets only.
    env_cfg.rewards.cmu_root_speed_profile = None
    env_cfg.rewards.cmu_torso_rhythm = None
    env_cfg.rewards.cmu_shoulder_rhythm = None
    env_cfg.rewards.cmu_elbow_rhythm = None
    env_cfg.rewards.cmu_hip_rhythm = None
    env_cfg.rewards.cmu_knee_rhythm = None
    env_cfg.rewards.cmu_arm_leg_antiphase = None
    env_cfg.rewards.arm_swing_amplitude = None
    env_cfg.rewards.arm_anti_phase = None
    env_cfg.rewards.arm_leg_rhythm_reward = None
    env_cfg.rewards.arm_compactness_reward = None
    env_cfg.rewards.swing_foot_forward_reach = None
    env_cfg.rewards.stride_length = None
    env_cfg.rewards.stride_frequency = None
    env_cfg.rewards.stance_width_target = None

    # Keep arm/contact guards strong: arm safety is still a gate for this branch.
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-34.0,
        params={"center_margin": 0.055, "min_hand_separation": 0.17, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-22.0,
        params={"min_distance": 0.14, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(
        func=right_arm_front_of_torso_l2,
        weight=-55.0,
        params={"front_margin": 0.035, "inward_margin": 0.015, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(
        func=hand_torso_proximity_l2,
        weight=-40.0,
        params={"min_distance": 0.17, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(
        func=hand_leg_proximity_l2,
        weight=-30.0,
        params={"min_distance": 0.15, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-55.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.20,
        params={"max_shoulder_pitch": 1.10, "max_shoulder_roll": 0.50, "max_shoulder_yaw": 0.65, "max_shoulder_vel": 5.0, "min_elbow_bend": 0.15, "max_elbow_bend": 1.85, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-7.0,
        params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-2.5,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )

    target_path = _DEFAULT_CMU_UPPER_TARGETS_PATH
    # Upper-body imitation is weak: shoulder pitch + elbow pitch only are meaningful at first.
    env_cfg.rewards.cmu_upper_left_shoulder_pitch = RewTerm(
        func=cmu_upper_body_joint_target_reward,
        weight=0.16,
        params={"joint_name": "left_shoulder_pitch_joint", "std": 0.34, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_right_shoulder_pitch = RewTerm(
        func=cmu_upper_body_joint_target_reward,
        weight=0.16,
        params={"joint_name": "right_shoulder_pitch_joint", "std": 0.34, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_left_elbow_pitch = RewTerm(
        func=cmu_upper_body_joint_target_reward,
        weight=0.12,
        params={"joint_name": "left_elbow_pitch_joint", "std": 0.42, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_right_elbow_pitch = RewTerm(
        func=cmu_upper_body_joint_target_reward,
        weight=0.12,
        params={"joint_name": "right_elbow_pitch_joint", "std": 0.42, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_shoulder_phase = RewTerm(
        func=cmu_upper_body_joint_velocity_rhythm_reward,
        weight=0.08,
        params={"left_joint_name": "left_shoulder_pitch_joint", "right_joint_name": "right_shoulder_pitch_joint", "left_target_key": "left_shoulder_pitch_joint", "right_target_key": "right_shoulder_pitch_joint", "std": 0.80, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_elbow_phase = RewTerm(
        func=cmu_upper_body_joint_velocity_rhythm_reward,
        weight=0.06,
        params={"left_joint_name": "left_elbow_pitch_joint", "right_joint_name": "right_elbow_pitch_joint", "left_target_key": "left_elbow_pitch_joint", "right_target_key": "right_elbow_pitch_joint", "std": 0.85, "min_speed": 0.35, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_upper_arm_leg_antiphase = RewTerm(
        func=cmu_arm_leg_antiphase_reward,
        weight=0.08,
        params={"std": 0.70, "min_speed": 0.35, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )



def _apply_fixed_roller_cmu_phase_upper_body_v2_tuning(env_cfg) -> None:
    """CMUPhaseUpperBodyV2: G1-leg-phase synchronized task-space upper-body CMU style."""
    _apply_fixed_roller_distance_endurance_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.45, 1.22)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    phase_offset = float(os.environ.get("G1_CMU_PHASE_OFFSET", "0.5"))
    target_path = os.environ.get("G1_CMU_UPPER_BODY_TARGETS", _DEFAULT_CMU_UPPER_TARGETS_PATH)

    # Task remains dominant, roughly 80-90% of design pressure.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.80
    env_cfg.rewards.forward_velocity_bonus.weight = 2.25
    env_cfg.rewards.forward_progress.weight = 22.5
    env_cfg.rewards.rear_stance_reward.weight = 2.15
    env_cfg.rewards.propulsion_reward.weight = 1.95
    env_cfg.rewards.braking_penalty.weight = -47.0
    env_cfg.rewards.fast_forward_velocity_bonus = RewTerm(
        func=fast_forward_velocity_bonus,
        weight=0.46,
        params={"target_speed": 1.22, "speed_cap": 1.75, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.lateral_velocity_penalty = RewTerm(func=lateral_velocity_l2, weight=-0.10, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.lateral_drift_penalty = RewTerm(func=lateral_drift_l2, weight=-0.0010, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.yaw_rate_penalty = RewTerm(func=yaw_rate_l2, weight=-0.025, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.yaw_drift_penalty = RewTerm(func=yaw_drift_l2, weight=-0.09, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.06,
        params={"lateral_ratio_std": 0.08, "speed_gate_min": 0.55, "speed_gate_width": 0.50, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.good_low_forward_lean = RewTerm(
        func=good_low_forward_lean_bonus,
        weight=0.20,
        params={"low_height": 0.58, "min_speed": 0.85, "max_pitch": math.radians(24.0), "max_roll": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-60.0,
        params={"low_height": 0.52, "min_speed": 0.65, "max_pitch": math.radians(25.0), "max_roll": math.radians(22.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)

    for name in (
        "cmu_root_speed_profile", "cmu_torso_rhythm", "cmu_shoulder_rhythm", "cmu_elbow_rhythm",
        "cmu_hip_rhythm", "cmu_knee_rhythm", "cmu_arm_leg_antiphase", "cmu_upper_left_shoulder_pitch",
        "cmu_upper_right_shoulder_pitch", "cmu_upper_left_elbow_pitch", "cmu_upper_right_elbow_pitch",
        "cmu_upper_shoulder_phase", "cmu_upper_elbow_phase", "cmu_upper_arm_leg_antiphase",
        "cmu_residual_left_shoulder_pitch", "cmu_residual_right_shoulder_pitch", "cmu_residual_left_elbow_pitch",
        "cmu_residual_right_elbow_pitch", "cmu_residual_shoulder_phase", "cmu_residual_elbow_phase",
        "cmu_residual_arm_leg_antiphase", "arm_swing_amplitude", "arm_anti_phase", "arm_leg_rhythm_reward",
        "arm_compactness_reward", "swing_foot_forward_reach", "stride_length", "stride_frequency", "stance_width_target",
    ):
        if hasattr(env_cfg.rewards, name):
            setattr(env_cfg.rewards, name, None)

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.safe_arm_mask = RewTerm(
        func=safe_arm_mask_reward,
        weight=0.06,
        params={"min_hand_torso_distance": 0.20, "min_elbow_torso_distance": 0.16, "min_hand_leg_distance": 0.17, "center_margin": 0.065, "right_front_margin": 0.030, "right_inward_margin": 0.012, "contact_threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.arm_crossing_penalty = RewTerm(func=arm_crossing_l2, weight=-46.0, params={"center_margin": 0.060, "min_hand_separation": 0.19, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(func=arm_leg_proximity_l2, weight=-34.0, params={"min_distance": 0.16, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(func=right_arm_front_of_torso_l2, weight=-86.0, params={"front_margin": 0.030, "inward_margin": 0.012, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_cross_midline_penalty = RewTerm(func=arm_cross_midline_l2, weight=-50.0, params={"center_margin": 0.060, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(func=hand_torso_proximity_l2, weight=-64.0, params={"min_distance": 0.19, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(func=hand_leg_proximity_l2, weight=-42.0, params={"min_distance": 0.17, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(func=arm_ground_contact_l1, weight=-72.0, params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg})
    env_cfg.rewards.arm_excess_penalty = RewTerm(func=arm_excess_l2, weight=-0.22, params={"max_shoulder_pitch": 1.10, "max_shoulder_roll": 0.50, "max_shoulder_yaw": 0.65, "max_shoulder_vel": 5.2, "min_elbow_bend": 0.16, "max_elbow_bend": 1.85, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.foot_crossing_penalty = RewTerm(func=foot_crossing_l2, weight=-6.0, params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg})
    env_cfg.rewards.knee_inward_penalty = RewTerm(func=knee_inward_l2, weight=-2.0, params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")})

    # Task-space CMU style: leg-phase synchronized, safety gated, no lower-body or exact angle imitation.
    env_cfg.rewards.cmu_v2_hand_relative_trajectory = RewTerm(
        func=cmu_v2_hand_relative_trajectory_reward,
        weight=0.18,
        params={"phase_offset": phase_offset, "target_path": target_path, "std": 0.85, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_v2_elbow_bend_range = RewTerm(
        func=cmu_v2_elbow_bend_range_reward,
        weight=0.12,
        params={"target_elbow_bend": 0.95, "std": 0.60, "min_elbow_bend": 0.25, "max_elbow_bend": 1.75, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_v2_arm_compact_sprint_posture = RewTerm(
        func=cmu_v2_arm_compact_sprint_posture_reward,
        weight=0.13,
        params={"min_hand_torso": 0.20, "max_hand_torso": 0.50, "max_lateral": 0.40, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_v2_arm_leg_phase = RewTerm(
        func=cmu_v2_arm_leg_phase_reward,
        weight=0.14,
        params={"phase_offset": phase_offset, "std": 0.80, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_v2_style_similarity = RewTerm(
        func=cmu_v2_style_similarity_reward,
        weight=0.12,
        params={"phase_offset": phase_offset, "target_path": target_path, "std": 1.00, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )

def _apply_fixed_roller_cmu_residual_upper_body_tuning(env_cfg) -> None:
    """CMUResidualUpperBody: DistanceEndurance gait with tiny safe-gated upper-body residual style."""
    _apply_fixed_roller_distance_endurance_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.45, 1.20)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    # Task rewards stay dominant; CMU only nudges safe upper-body style.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.85
    env_cfg.rewards.forward_velocity_bonus.weight = 2.30
    env_cfg.rewards.forward_progress.weight = 23.0
    env_cfg.rewards.rear_stance_reward.weight = 2.20
    env_cfg.rewards.propulsion_reward.weight = 2.00
    env_cfg.rewards.braking_penalty.weight = -48.0
    env_cfg.rewards.fast_forward_velocity_bonus = RewTerm(
        func=fast_forward_velocity_bonus,
        weight=0.48,
        params={"target_speed": 1.22, "speed_cap": 1.75, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Weak/moderate straightness only; do not crush the running strategy.
    env_cfg.rewards.lateral_velocity_penalty = RewTerm(
        func=lateral_velocity_l2,
        weight=-0.10,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_drift_penalty = RewTerm(
        func=lateral_drift_l2,
        weight=-0.0010,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.yaw_rate_penalty = RewTerm(
        func=yaw_rate_l2,
        weight=-0.025,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.09,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.06,
        params={"lateral_ratio_std": 0.08, "speed_gate_min": 0.55, "speed_gate_width": 0.50, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.good_low_forward_lean = RewTerm(
        func=good_low_forward_lean_bonus,
        weight=0.20,
        params={"low_height": 0.58, "min_speed": 0.85, "max_pitch": math.radians(24.0), "max_roll": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-60.0,
        params={"low_height": 0.52, "min_speed": 0.65, "max_pitch": math.radians(25.0), "max_roll": math.radians(22.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)

    # Disable old CMU branches and any large arm-swing incentives.
    for name in (
        "cmu_root_speed_profile", "cmu_torso_rhythm", "cmu_shoulder_rhythm", "cmu_elbow_rhythm",
        "cmu_hip_rhythm", "cmu_knee_rhythm", "cmu_arm_leg_antiphase", "arm_swing_amplitude",
        "arm_anti_phase", "arm_leg_rhythm_reward", "arm_compactness_reward", "swing_foot_forward_reach",
        "stride_length", "stride_frequency", "stance_width_target",
        "cmu_upper_left_shoulder_pitch", "cmu_upper_right_shoulder_pitch", "cmu_upper_left_elbow_pitch",
        "cmu_upper_right_elbow_pitch", "cmu_upper_shoulder_phase", "cmu_upper_elbow_phase", "cmu_upper_arm_leg_antiphase",
    ):
        if hasattr(env_cfg.rewards, name):
            setattr(env_cfg.rewards, name, None)

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    # Strong safety gate/penalties: if unsafe, CMU residual reward becomes zero and penalties dominate.
    env_cfg.rewards.safe_arm_mask = RewTerm(
        func=safe_arm_mask_reward,
        weight=0.04,
        params={
            "min_hand_torso_distance": 0.21,
            "min_elbow_torso_distance": 0.17,
            "min_hand_leg_distance": 0.18,
            "center_margin": 0.070,
            "right_front_margin": 0.030,
            "right_inward_margin": 0.012,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-44.0,
        params={"center_margin": 0.060, "min_hand_separation": 0.19, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-34.0,
        params={"min_distance": 0.16, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(
        func=right_arm_front_of_torso_l2,
        weight=-82.0,
        params={"front_margin": 0.030, "inward_margin": 0.012, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_cross_midline_penalty = RewTerm(
        func=arm_cross_midline_l2,
        weight=-48.0,
        params={"center_margin": 0.060, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(
        func=hand_torso_proximity_l2,
        weight=-62.0,
        params={"min_distance": 0.20, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(
        func=hand_leg_proximity_l2,
        weight=-42.0,
        params={"min_distance": 0.17, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-70.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.26,
        params={"max_shoulder_pitch": 1.00, "max_shoulder_roll": 0.42, "max_shoulder_yaw": 0.55, "max_shoulder_vel": 4.5, "min_elbow_bend": 0.18, "max_elbow_bend": 1.70, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-6.0,
        params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-2.0,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )

    target_path = _DEFAULT_CMU_UPPER_TARGETS_PATH
    # Residual/style rewards: safe-gated, low-weight, broad std, default-pose residuals only.
    env_cfg.rewards.cmu_residual_left_shoulder_pitch = RewTerm(
        func=cmu_residual_upper_body_joint_reward,
        weight=0.055,
        params={"joint_name": "left_shoulder_pitch_joint", "residual_scale": 0.18, "std": 0.70, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_right_shoulder_pitch = RewTerm(
        func=cmu_residual_upper_body_joint_reward,
        weight=0.055,
        params={"joint_name": "right_shoulder_pitch_joint", "residual_scale": 0.18, "std": 0.70, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_left_elbow_pitch = RewTerm(
        func=cmu_residual_upper_body_joint_reward,
        weight=0.040,
        params={"joint_name": "left_elbow_pitch_joint", "residual_scale": 0.28, "std": 0.80, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_right_elbow_pitch = RewTerm(
        func=cmu_residual_upper_body_joint_reward,
        weight=0.040,
        params={"joint_name": "right_elbow_pitch_joint", "residual_scale": 0.28, "std": 0.80, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_shoulder_phase = RewTerm(
        func=cmu_residual_upper_body_phase_reward,
        weight=0.050,
        params={"left_joint_name": "left_shoulder_pitch_joint", "right_joint_name": "right_shoulder_pitch_joint", "left_target_key": "left_shoulder_pitch_joint", "right_target_key": "right_shoulder_pitch_joint", "std": 1.10, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_elbow_phase = RewTerm(
        func=cmu_residual_upper_body_phase_reward,
        weight=0.035,
        params={"left_joint_name": "left_elbow_pitch_joint", "right_joint_name": "right_elbow_pitch_joint", "left_target_key": "left_elbow_pitch_joint", "right_target_key": "right_elbow_pitch_joint", "std": 1.15, "min_speed": 0.45, "target_path": target_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_residual_arm_leg_antiphase = RewTerm(
        func=cmu_residual_arm_leg_antiphase_reward,
        weight=0.045,
        params={"std": 0.95, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )

def _apply_fixed_roller_cmu_run_imitation_tuning(env_cfg) -> None:
    """CMURunImitation: mix distance task rewards with soft CMU running-rhythm imitation."""
    _apply_fixed_roller_fast_distance_reach_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.50, 1.30)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    # Task/safety remains dominant: keep speed, progress, rear propulsion, contact safety, and mild lane discipline.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.65
    env_cfg.rewards.forward_velocity_bonus.weight = 2.20
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.52
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.25
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 1.80
    env_cfg.rewards.forward_progress.weight = 23.0
    env_cfg.rewards.rear_stance_reward.weight = 2.30
    env_cfg.rewards.propulsion_reward.weight = 2.15
    env_cfg.rewards.braking_penalty.weight = -50.0
    env_cfg.rewards.lateral_velocity_penalty.weight = -0.16
    env_cfg.rewards.lateral_drift_penalty.weight = -0.0022
    env_cfg.rewards.yaw_rate_penalty.weight = -0.040
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.18,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.10,
        params={"lateral_ratio_std": 0.06, "speed_gate_min": 0.55, "speed_gate_width": 0.50, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Height: allow good low forward lean; punish slow collapse, not low_base_height alone.
    env_cfg.rewards.good_low_forward_lean = RewTerm(
        func=good_low_forward_lean_bonus,
        weight=0.18,
        params={"low_height": 0.58, "min_speed": 0.85, "max_pitch": math.radians(24.0), "max_roll": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-75.0,
        params={"low_height": 0.52, "min_speed": 0.65, "max_pitch": math.radians(25.0), "max_roll": math.radians(22.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62.weight = 0.30
    env_cfg.rewards.height_below_0p60.weight = -45.0
    env_cfg.rewards.height_below_0p58.weight = -75.0
    env_cfg.rewards.height_below_0p55.weight = -350.0
    env_cfg.rewards.height_below_0p52.weight = -650.0
    env_cfg.rewards.height_below_0p50.weight = -900.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.40

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    # Remove/soften handcrafted form rewards that overlap with CMU imitation.
    env_cfg.rewards.arm_swing_amplitude = None
    env_cfg.rewards.arm_anti_phase = None
    env_cfg.rewards.arm_leg_rhythm_reward = None
    env_cfg.rewards.swing_foot_forward_reach = None
    env_cfg.rewards.stride_length = None
    env_cfg.rewards.stride_frequency = None
    env_cfg.rewards.arm_compactness_reward = None
    env_cfg.rewards.stance_width_target = None

    # Keep guards: contact clean, arm interference, foot crossing, knee inward.
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-32.0,
        params={"center_margin": 0.055, "min_hand_separation": 0.17, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-22.0,
        params={"min_distance": 0.14, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(
        func=right_arm_front_of_torso_l2,
        weight=-55.0,
        params={"front_margin": 0.035, "inward_margin": 0.015, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(
        func=hand_torso_proximity_l2,
        weight=-38.0,
        params={"min_distance": 0.17, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(
        func=hand_leg_proximity_l2,
        weight=-32.0,
        params={"min_distance": 0.15, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-55.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.20,
        params={"max_shoulder_pitch": 1.10, "max_shoulder_roll": 0.52, "max_shoulder_yaw": 0.70, "max_shoulder_vel": 5.2, "min_elbow_bend": 0.18, "max_elbow_bend": 1.60, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-8.0,
        params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-3.0,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )

    # CMU imitation terms: soft normalized rhythm/profile tracking, roughly 30-50% of form shaping.
    feature_path = _DEFAULT_CMU_FEATURES_PATH
    env_cfg.rewards.cmu_root_speed_profile = RewTerm(
        func=cmu_root_speed_profile_reward,
        weight=0.75,
        params={"std": 0.34, "target_speed": 1.25, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_torso_rhythm = RewTerm(
        func=cmu_torso_rhythm_reward,
        weight=0.30,
        params={"std": 0.62, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_shoulder_rhythm = RewTerm(
        func=cmu_joint_rhythm_reward,
        weight=0.34,
        params={"feature_key": "shoulder_pitch_rhythm_norm", "joint_tokens": ("shoulder", "pitch"), "std": 0.62, "max_vel": 8.0, "min_speed": 0.45, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_elbow_rhythm = RewTerm(
        func=cmu_joint_rhythm_reward,
        weight=0.24,
        params={"feature_key": "elbow_rhythm_norm", "joint_tokens": ("elbow",), "std": 0.62, "max_vel": 8.0, "min_speed": 0.45, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_hip_rhythm = RewTerm(
        func=cmu_joint_rhythm_reward,
        weight=0.42,
        params={"feature_key": "hip_rhythm_norm", "joint_tokens": ("hip", "pitch"), "std": 0.60, "max_vel": 8.0, "min_speed": 0.45, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_knee_rhythm = RewTerm(
        func=cmu_joint_rhythm_reward,
        weight=0.36,
        params={"feature_key": "knee_rhythm_norm", "joint_tokens": ("knee",), "std": 0.60, "max_vel": 8.0, "min_speed": 0.45, "feature_path": feature_path, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.cmu_arm_leg_antiphase = RewTerm(
        func=cmu_arm_leg_antiphase_reward,
        weight=0.24,
        params={"std": 0.55, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )


def _apply_fixed_roller_sprint_form_v2_warmup_tuning(env_cfg) -> None:
    """SprintFormV2Warmup: preserve ArmGuard safety but prioritize forward experience collection."""
    _apply_fixed_roller_fast_sprint_v2_arm_guard_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.60, 1.30)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    # Warmup goal: collect forward-running experience before strict sprint form pressure.
    env_cfg.actions.joint_pos.scale = 0.60
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 4.20
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.42
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.10
    env_cfg.rewards.forward_velocity_bonus.weight = 2.90
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.32
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.15
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 1.70
    env_cfg.rewards.forward_progress.weight = 32.0

    # Let the policy move first; recover lane/yaw discipline later.
    env_cfg.rewards.lateral_velocity_penalty.weight = -0.10
    env_cfg.rewards.lateral_drift_penalty.weight = -0.0015
    env_cfg.rewards.yaw_rate_penalty.weight = -0.025
    if getattr(env_cfg.rewards, "yaw_drift_penalty", None) is not None:
        env_cfg.rewards.yaw_drift_penalty.weight = -0.12
    if getattr(env_cfg.rewards, "heading_alignment", None) is not None:
        env_cfg.rewards.heading_alignment.weight = 0.10
    if getattr(env_cfg.rewards, "path_straightness", None) is not None:
        env_cfg.rewards.path_straightness.weight = 0.06

    # Height pressure is softened for warmup. Contacts/orientation remain guarded.
    env_cfg.rewards.base_height_l2.weight = -8.0
    env_cfg.rewards.base_height_l2.params["target_height"] = 0.66
    env_cfg.rewards.height_survival_0p62.weight = 0.18
    env_cfg.rewards.height_below_0p60.weight = -10.0
    env_cfg.rewards.height_below_0p58.weight = -18.0
    env_cfg.rewards.height_below_0p55.weight = -70.0
    env_cfg.rewards.height_below_0p52.weight = -140.0
    env_cfg.rewards.height_below_0p50.weight = -260.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.34
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(76.0)
    env_cfg.rewards.good_low_forward_lean.weight = 0.18
    env_cfg.rewards.good_low_forward_lean.params["low_height"] = 0.58
    env_cfg.rewards.good_low_forward_lean.params["min_speed"] = 0.75
    env_cfg.rewards.bad_low_collapse.weight = -42.0
    env_cfg.rewards.bad_low_collapse.params["low_height"] = 0.50
    env_cfg.rewards.bad_low_collapse.params["min_speed"] = 0.55
    env_cfg.rewards.bad_low_collapse.params["max_pitch"] = math.radians(30.0)
    env_cfg.rewards.bad_low_collapse.params["max_roll"] = math.radians(25.0)

    # Keep propulsion, but reduce harsh braking/form penalties that can prevent exploration.
    env_cfg.rewards.rear_stance_reward.weight = 1.85
    env_cfg.rewards.propulsion_reward.weight = 1.90
    env_cfg.rewards.rear_foot_push_duration_reward.weight = 0.42
    env_cfg.rewards.positive_acceleration_during_rear_stance.weight = 0.16
    env_cfg.rewards.braking_penalty.weight = -22.0
    env_cfg.rewards.braking_contact_penalty.weight = -16.0
    env_cfg.rewards.excessive_front_contact_penalty.weight = -10.0
    env_cfg.rewards.foot_too_far_behind_com_penalty.weight = -10.0

    # ArmGuard stays active; posture reward remains weak.
    env_cfg.rewards.compact_elbow_bent_posture_reward.weight = 0.035
    env_cfg.rewards.arm_crossing_penalty.weight = -32.0
    env_cfg.rewards.arm_leg_proximity_penalty.weight = -22.0
    env_cfg.rewards.arm_ground_contact_penalty.weight = -55.0
    env_cfg.rewards.right_arm_front_of_torso_penalty.weight = -78.0
    env_cfg.rewards.arm_cross_midline_penalty.weight = -58.0
    env_cfg.rewards.hand_torso_proximity_penalty.weight = -48.0
    env_cfg.rewards.hand_leg_proximity_penalty.weight = -34.0
    env_cfg.rewards.arm_excess_penalty.weight = -0.18

    # Loosen motion regularization for getting moving.
    env_cfg.rewards.action_rate_l2.weight = -0.003
    env_cfg.rewards.dof_torques_l2.weight = -2.0e-6
    env_cfg.rewards.joint_vel_l2.weight = -5.0e-5
    env_cfg.rewards.feet_slide.weight = -0.16
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.04
    env_cfg.rewards.pitch_upper_bound.weight = -18.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(28.0)
    env_cfg.rewards.pitch_backward_bound.weight = -6.0
    env_cfg.rewards.roll_upper_bound.weight = -18.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(24.0)

    env_cfg.rewards.stance_width_target.weight = 0.08
    env_cfg.rewards.foot_crossing_penalty.weight = -5.0
    env_cfg.rewards.knee_inward_penalty.weight = -2.0
    env_cfg.rewards.lateral_foot_motion_penalty.weight = -0.02
    env_cfg.rewards.swing_foot_forward_reach.weight = 0.16
    env_cfg.rewards.stride_length.weight = 0.10
    env_cfg.rewards.undesired_contacts.weight = -14.0


def _apply_fixed_roller_sprint_form_tuning(env_cfg) -> None:
    """Sprint-form continuation from FastDistanceReach without static pose bias."""
    _apply_fixed_roller_fast_distance_reach_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.70, 1.50)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.03, 0.03)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0

    env_cfg.actions.joint_pos.scale = 0.64
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.85
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.32
    env_cfg.rewards.forward_velocity_bonus.weight = 2.15
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.55
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.35
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 1.85
    env_cfg.rewards.forward_progress.weight = 24.0

    env_cfg.rewards.lateral_velocity_penalty.weight = -0.28
    env_cfg.rewards.lateral_drift_penalty.weight = -0.006
    env_cfg.rewards.yaw_rate_penalty.weight = -0.07
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.55,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.heading_alignment = RewTerm(
        func=heading_alignment_reward,
        weight=0.45,
        params={"std": math.radians(8.0), "speed_gate_min": 0.6, "speed_gate_width": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.35,
        params={"lateral_ratio_std": 0.035, "speed_gate_min": 0.6, "speed_gate_width": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.arm_swing_amplitude = RewTerm(
        func=arm_swing_amplitude_reward,
        weight=0.25,
        params={"min_speed": 0.7, "target_vel": 3.0, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_anti_phase = RewTerm(
        func=arm_anti_phase_reward,
        weight=0.18,
        params={"min_speed": 0.7, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_swing_excess = RewTerm(
        func=arm_swing_excess_l2,
        weight=-0.03,
        params={"max_vel": 7.5, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_posture_guard = RewTerm(
        func=arm_posture_guard_l2,
        weight=-0.08,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.stance_width_target = RewTerm(
        func=stance_width_target_reward,
        weight=0.35,
        params={"target_width": 0.22, "std": 0.08, "speed_gate_min": 0.5, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-8.0,
        params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.lateral_foot_motion_penalty = RewTerm(
        func=excessive_lateral_foot_motion_l2,
        weight=-0.05,
        params={"speed_gate_min": 0.5, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-4.0,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )

    env_cfg.rewards.rear_stance_reward.weight = 2.55
    env_cfg.rewards.rear_stance_reward.params["min_offset"] = 0.05
    env_cfg.rewards.rear_stance_reward.params["max_offset"] = 0.27
    env_cfg.rewards.propulsion_reward.weight = 2.45
    env_cfg.rewards.propulsion_reward.params["relative_speed_scale"] = 1.35
    env_cfg.rewards.braking_penalty.weight = -56.0
    env_cfg.rewards.braking_penalty.params["margin"] = 0.01
    env_cfg.rewards.foot_too_far_behind_com_penalty.weight = -24.0
    env_cfg.rewards.foot_too_far_behind_com_penalty.params["max_offset"] = 0.30
    env_cfg.rewards.swing_foot_forward_reach = RewTerm(
        func=swing_foot_forward_reach_reward,
        weight=0.55,
        params={"min_reach": 0.08, "max_reach": 0.34, "speed_gate_min": 0.7, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.stride_length = RewTerm(
        func=stride_length_reward,
        weight=0.35,
        params={"target_length": 0.42, "std": 0.16, "speed_gate_min": 0.7, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    env_cfg.rewards.dynamic_forward_lean.weight = 0.30
    env_cfg.rewards.dynamic_forward_lean.params["pitch_per_mps"] = math.radians(5.5)
    env_cfg.rewards.dynamic_forward_lean.params["max_pitch"] = math.radians(12.0)
    env_cfg.rewards.good_low_forward_lean.weight = 0.20
    env_cfg.rewards.good_low_forward_lean.params["low_height"] = 0.60
    env_cfg.rewards.good_low_forward_lean.params["min_speed"] = 0.95
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-120.0,
        params={"low_height": 0.58, "min_speed": 0.75, "max_pitch": math.radians(24.0), "max_roll": math.radians(20.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62.weight = 0.55
    env_cfg.rewards.height_below_0p60.weight = -85.0
    env_cfg.rewards.height_below_0p58.weight = -135.0
    env_cfg.rewards.height_below_0p55.weight = -520.0
    env_cfg.rewards.height_below_0p52.weight = -760.0
    env_cfg.rewards.height_below_0p50.weight = -980.0
    env_cfg.rewards.pitch_upper_bound.weight = -44.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(22.0)
    env_cfg.rewards.pitch_backward_bound.weight = -12.0
    env_cfg.rewards.roll_upper_bound.weight = -34.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(19.0)
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08
    env_cfg.rewards.feet_slide.weight = -0.26
    env_cfg.rewards.action_rate_l2.weight = -0.0065
    env_cfg.rewards.dof_torques_l2.weight = -3.2e-6
    env_cfg.rewards.undesired_contacts.weight = -12.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)

def _apply_fixed_roller_sprint_form_v2_tuning(env_cfg) -> None:
    """SprintFormV2: compact-arm, straight sprint continuation from safe distance checkpoints."""
    _apply_fixed_roller_fast_distance_reach_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.70, 1.40)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.03, 0.03)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    # Keep the proven actuator setup, but avoid over-driving arms into the previous tangling mode.
    env_cfg.actions.joint_pos.scale = 0.62
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.85
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.32
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.18
    env_cfg.rewards.forward_velocity_bonus.weight = 2.12
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.50
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.30
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 1.75
    env_cfg.rewards.forward_progress.weight = 24.0

    # Straight-lane sprint discipline for 100m/250m/500m evaluation.
    env_cfg.rewards.lateral_velocity_penalty.weight = -0.34
    env_cfg.rewards.lateral_drift_penalty.weight = -0.010
    env_cfg.rewards.yaw_rate_penalty.weight = -0.085
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-0.70,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.heading_alignment = RewTerm(
        func=heading_alignment_reward,
        weight=0.55,
        params={"std": math.radians(7.0), "speed_gate_min": 0.65, "speed_gate_width": 0.40, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=0.45,
        params={"lateral_ratio_std": 0.030, "speed_gate_min": 0.65, "speed_gate_width": 0.40, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Compact arm carriage: arms stabilize rhythm, but never become the propulsion objective.
    env_cfg.rewards.arm_compactness_reward = RewTerm(
        func=arm_compactness_reward,
        weight=0.22,
        params={"min_speed": 0.7, "max_hand_lateral": 0.38, "target_elbow_bend": 0.85, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-28.0,
        params={"center_margin": 0.04, "min_hand_separation": 0.14, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-18.0,
        params={"min_distance": 0.11, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-45.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": SceneEntityCfg("contact_forces")},
    )
    env_cfg.rewards.arm_leg_rhythm_reward = RewTerm(
        func=arm_leg_rhythm_reward,
        weight=0.10,
        params={"min_speed": 0.7, "scale": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.20,
        params={
            "max_shoulder_pitch": 1.15,
            "max_shoulder_roll": 0.55,
            "max_shoulder_yaw": 0.75,
            "max_shoulder_vel": 5.5,
            "min_elbow_bend": 0.18,
            "max_elbow_bend": 1.65,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # Disable the old amplitude/anti-phase arm incentives if inherited by future edits.
    env_cfg.rewards.arm_swing_amplitude = None
    env_cfg.rewards.arm_anti_phase = None

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.stance_width_target = RewTerm(
        func=stance_width_target_reward,
        weight=0.42,
        params={"target_width": 0.23, "std": 0.075, "speed_gate_min": 0.55, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-12.0,
        params={"margin": 0.035, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-6.0,
        params={"margin": 0.025, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_foot_motion_penalty = RewTerm(
        func=excessive_lateral_foot_motion_l2,
        weight=-0.08,
        params={"speed_gate_min": 0.55, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    env_cfg.rewards.rear_stance_reward.weight = 2.65
    env_cfg.rewards.rear_stance_reward.params["min_offset"] = 0.05
    env_cfg.rewards.rear_stance_reward.params["max_offset"] = 0.27
    env_cfg.rewards.propulsion_reward.weight = 2.55
    env_cfg.rewards.propulsion_reward.params["relative_speed_scale"] = 1.30
    env_cfg.rewards.rear_foot_push_duration_reward = RewTerm(
        func=rear_foot_push_duration_reward,
        weight=0.85,
        params={"min_offset": 0.06, "contact_threshold": 1.0, "speed_gate_min": 0.70, "relative_speed_scale": 1.2, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.positive_acceleration_during_rear_stance = RewTerm(
        func=positive_acceleration_during_rear_stance_reward,
        weight=0.25,
        params={"min_offset": 0.05, "contact_threshold": 1.0, "speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.braking_penalty.weight = -60.0
    env_cfg.rewards.braking_penalty.params["margin"] = 0.012
    env_cfg.rewards.braking_contact_penalty = RewTerm(
        func=braking_ratio_penalty_l2,
        weight=-48.0,
        params={"contact_threshold": 1.0, "speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty.weight = -24.0
    env_cfg.rewards.foot_too_far_behind_com_penalty.params["max_offset"] = 0.30

    env_cfg.rewards.swing_foot_forward_reach = RewTerm(
        func=swing_foot_forward_reach_reward,
        weight=0.55,
        params={"min_reach": 0.08, "max_reach": 0.32, "speed_gate_min": 0.7, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.stride_length = RewTerm(
        func=stride_length_reward,
        weight=0.35,
        params={"target_length": 0.40, "std": 0.15, "speed_gate_min": 0.7, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.stride_frequency = RewTerm(
        func=stride_frequency_reward,
        weight=0.16,
        params={"speed_gate_min": 0.70, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.excessive_front_contact_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=-34.0,
        params={"margin": -0.02, "contact_threshold": 1.0, "speed_gate_min": 0.65, "speed_gate_width": 0.40, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.braking_ratio_penalty = RewTerm(
        func=braking_ratio_penalty_l2,
        weight=-32.0,
        params={"contact_threshold": 1.0, "speed_gate_min": 0.65, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    # Good low forward lean is allowed; only slow/unstable collapse is punished strongly.
    env_cfg.rewards.dynamic_forward_lean.weight = 0.24
    env_cfg.rewards.dynamic_forward_lean.params["pitch_per_mps"] = math.radians(5.0)
    env_cfg.rewards.dynamic_forward_lean.params["max_pitch"] = math.radians(12.0)
    env_cfg.rewards.good_low_forward_lean.weight = 0.24
    env_cfg.rewards.good_low_forward_lean.params["low_height"] = 0.60
    env_cfg.rewards.good_low_forward_lean.params["min_speed"] = 0.95
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-130.0,
        params={"low_height": 0.57, "min_speed": 0.75, "max_pitch": math.radians(24.0), "max_roll": math.radians(20.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62.weight = 0.45
    env_cfg.rewards.height_below_0p60.weight = -65.0
    env_cfg.rewards.height_below_0p58.weight = -100.0
    env_cfg.rewards.height_below_0p55.weight = -480.0
    env_cfg.rewards.height_below_0p52.weight = -720.0
    env_cfg.rewards.height_below_0p50.weight = -960.0
    env_cfg.rewards.pitch_upper_bound.weight = -46.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(22.0)
    env_cfg.rewards.pitch_backward_bound.weight = -12.0
    env_cfg.rewards.roll_upper_bound.weight = -38.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(19.0)
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08
    env_cfg.rewards.feet_slide.weight = -0.27
    env_cfg.rewards.action_rate_l2.weight = -0.0065
    env_cfg.rewards.dof_torques_l2.weight = -3.2e-6
    env_cfg.rewards.undesired_contacts.weight = -14.0

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)


def _apply_fixed_roller_sprint_form_v2_straight_tuning(env_cfg) -> None:
    """SprintFormV2Straight: V2 compact-arm form with stronger lane/yaw discipline."""
    _apply_fixed_roller_sprint_form_v2_tuning(env_cfg)

    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.70, 1.40)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0

    # Stronger straightness than V2, while keeping forward progress large enough to avoid freezing.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.75
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.08
    env_cfg.rewards.forward_velocity_bonus.weight = 2.10
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.46
    env_cfg.rewards.forward_progress.weight = 23.5
    env_cfg.rewards.lateral_velocity_penalty.weight = -0.85
    env_cfg.rewards.lateral_drift_penalty.weight = -0.045
    env_cfg.rewards.yaw_rate_penalty.weight = -0.24
    env_cfg.rewards.yaw_drift_penalty.weight = -1.80
    env_cfg.rewards.heading_alignment.weight = 0.95
    env_cfg.rewards.heading_alignment.params["std"] = math.radians(4.5)
    env_cfg.rewards.heading_alignment.params["speed_gate_min"] = 0.60
    env_cfg.rewards.heading_alignment.params["speed_gate_width"] = 0.35
    env_cfg.rewards.path_straightness.weight = 0.90
    env_cfg.rewards.path_straightness.params["lateral_ratio_std"] = 0.016
    env_cfg.rewards.path_straightness.params["speed_gate_min"] = 0.60
    env_cfg.rewards.path_straightness.params["speed_gate_width"] = 0.35

    # Preserve V2 compact-arm safety; rhythm remains weak.
    env_cfg.rewards.arm_compactness_reward.weight = 0.22
    env_cfg.rewards.arm_crossing_penalty.weight = -28.0
    env_cfg.rewards.arm_leg_proximity_penalty.weight = -18.0
    env_cfg.rewards.arm_ground_contact_penalty.weight = -45.0
    env_cfg.rewards.arm_leg_rhythm_reward.weight = 0.06
    env_cfg.rewards.arm_excess_penalty.weight = -0.22

    # Preserve leg alignment/rear-foot push with a little extra lateral foot discipline.
    env_cfg.rewards.stance_width_target.weight = 0.44
    env_cfg.rewards.foot_crossing_penalty.weight = -13.0
    env_cfg.rewards.knee_inward_penalty.weight = -6.2
    env_cfg.rewards.lateral_foot_motion_penalty.weight = -0.11
    env_cfg.rewards.rear_stance_reward.weight = 2.55
    env_cfg.rewards.propulsion_reward.weight = 2.45
    env_cfg.rewards.rear_foot_push_duration_reward.weight = 0.78
    env_cfg.rewards.braking_penalty.weight = -58.0
    env_cfg.rewards.braking_contact_penalty.weight = -46.0

    # Keep good low forward lean allowance; collapse guard remains the safety gate.
    env_cfg.rewards.good_low_forward_lean.weight = 0.24
    env_cfg.rewards.bad_low_collapse.weight = -130.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)


def _apply_fixed_roller_straight_line_gate_tuning(env_cfg) -> None:
    """StraightLineGate: prioritize world +x lane/yaw stability before sprint-form shaping."""
    _apply_fixed_roller_fast_distance_reach_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.70, 1.30)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (8.0, 12.0)

    # Keep forward locomotion alive, but make every sideways/yaw leak expensive.
    env_cfg.actions.joint_pos.scale = 0.62
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.70
    env_cfg.rewards.track_lin_vel_xy_exp.params["std"] = 0.30
    env_cfg.rewards.track_ang_vel_z_exp.weight = 0.04
    env_cfg.rewards.forward_velocity_bonus.weight = 2.05
    env_cfg.rewards.fast_forward_velocity_bonus.weight = 0.42
    env_cfg.rewards.fast_forward_velocity_bonus.params["target_speed"] = 1.25
    env_cfg.rewards.fast_forward_velocity_bonus.params["speed_cap"] = 1.65
    env_cfg.rewards.forward_progress.weight = 22.5

    env_cfg.rewards.lateral_velocity_penalty.weight = -1.45
    env_cfg.rewards.lateral_drift_penalty.weight = -0.105
    env_cfg.rewards.yaw_rate_penalty.weight = -0.44
    env_cfg.rewards.yaw_drift_penalty = RewTerm(
        func=yaw_drift_l2,
        weight=-3.65,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.heading_alignment = RewTerm(
        func=heading_alignment_reward,
        weight=1.65,
        params={"std": math.radians(3.0), "speed_gate_min": 0.55, "speed_gate_width": 0.30, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.path_straightness = RewTerm(
        func=path_straightness_reward,
        weight=1.55,
        params={"lateral_ratio_std": 0.010, "speed_gate_min": 0.55, "speed_gate_width": 0.30, "asset_cfg": SceneEntityCfg("robot")},
    )

    # Arm motion is not the objective in this gate; keep only anti-tangle/contact guards.
    env_cfg.rewards.arm_swing_amplitude = None
    env_cfg.rewards.arm_anti_phase = None
    env_cfg.rewards.arm_compactness_reward = None
    env_cfg.rewards.arm_leg_rhythm_reward = None
    env_cfg.rewards.arm_crossing_penalty = RewTerm(
        func=arm_crossing_l2,
        weight=-20.0,
        params={"center_margin": 0.04, "min_hand_separation": 0.14, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(
        func=arm_leg_proximity_l2,
        weight=-12.0,
        params={"min_distance": 0.10, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(
        func=arm_ground_contact_l1,
        weight=-45.0,
        params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": SceneEntityCfg("contact_forces")},
    )
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.10,
        params={
            "max_shoulder_pitch": 1.25,
            "max_shoulder_roll": 0.62,
            "max_shoulder_yaw": 0.82,
            "max_shoulder_vel": 6.5,
            "min_elbow_bend": 0.10,
            "max_elbow_bend": 1.75,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.stance_width_target = RewTerm(
        func=stance_width_target_reward,
        weight=0.18,
        params={"target_width": 0.24, "std": 0.12, "speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.foot_crossing_penalty = RewTerm(
        func=foot_crossing_l2,
        weight=-7.0,
        params={"margin": 0.025, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.knee_inward_penalty = RewTerm(
        func=knee_inward_l2,
        weight=-2.0,
        params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.lateral_foot_motion_penalty = RewTerm(
        func=excessive_lateral_foot_motion_l2,
        weight=-0.05,
        params={"speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )

    env_cfg.rewards.rear_stance_reward.weight = 2.35
    env_cfg.rewards.rear_stance_reward.params["min_offset"] = 0.05
    env_cfg.rewards.rear_stance_reward.params["max_offset"] = 0.28
    env_cfg.rewards.propulsion_reward.weight = 2.30
    env_cfg.rewards.propulsion_reward.params["relative_speed_scale"] = 1.25
    env_cfg.rewards.rear_foot_push_duration_reward = RewTerm(
        func=rear_foot_push_duration_reward,
        weight=0.62,
        params={"min_offset": 0.06, "contact_threshold": 1.0, "speed_gate_min": 0.65, "relative_speed_scale": 1.15, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.positive_acceleration_during_rear_stance = RewTerm(
        func=positive_acceleration_during_rear_stance_reward,
        weight=0.20,
        params={"min_offset": 0.05, "contact_threshold": 1.0, "speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.braking_penalty.weight = -54.0
    env_cfg.rewards.braking_penalty.params["margin"] = 0.012
    env_cfg.rewards.braking_contact_penalty = RewTerm(
        func=braking_ratio_penalty_l2,
        weight=-42.0,
        params={"contact_threshold": 1.0, "speed_gate_min": 0.50, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg},
    )
    env_cfg.rewards.feet_slide.weight = -0.26
    env_cfg.rewards.no_foot_contact_penalty.weight = -0.08

    env_cfg.rewards.dynamic_forward_lean.weight = 0.22
    env_cfg.rewards.dynamic_forward_lean.params["pitch_per_mps"] = math.radians(5.0)
    env_cfg.rewards.dynamic_forward_lean.params["max_pitch"] = math.radians(12.0)
    env_cfg.rewards.good_low_forward_lean.weight = 0.18
    env_cfg.rewards.good_low_forward_lean.params["low_height"] = 0.60
    env_cfg.rewards.good_low_forward_lean.params["min_speed"] = 0.90
    env_cfg.rewards.bad_low_collapse = RewTerm(
        func=bad_low_collapse_l2,
        weight=-130.0,
        params={"low_height": 0.57, "min_speed": 0.75, "max_pitch": math.radians(24.0), "max_roll": math.radians(20.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_survival_0p62.weight = 0.45
    env_cfg.rewards.height_below_0p60.weight = -75.0
    env_cfg.rewards.height_below_0p58.weight = -120.0
    env_cfg.rewards.height_below_0p55.weight = -520.0
    env_cfg.rewards.height_below_0p52.weight = -760.0
    env_cfg.rewards.height_below_0p50.weight = -980.0
    env_cfg.rewards.pitch_upper_bound.weight = -46.0
    env_cfg.rewards.pitch_upper_bound.params["upper_pitch"] = math.radians(22.0)
    env_cfg.rewards.pitch_backward_bound.weight = -12.0
    env_cfg.rewards.roll_upper_bound.weight = -38.0
    env_cfg.rewards.roll_upper_bound.params["upper_roll"] = math.radians(19.0)
    env_cfg.rewards.action_rate_l2.weight = -0.0065
    env_cfg.rewards.dof_torques_l2.weight = -3.2e-6
    env_cfg.rewards.undesired_contacts.weight = -14.0

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"],
            ),
            "threshold": 1.0,
        },
    )
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(72.0)


def _apply_fixed_roller_foot_behind_com_tuning(env_cfg) -> None:
    """Foot-behind-COM curriculum: reward stance roller contact behind the base/COM proxy."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.00)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.35
    env_cfg.rewards.forward_velocity_bonus.weight = 1.9
    env_cfg.rewards.flat_orientation_l2.weight = -6.5
    env_cfg.rewards.pitch_drift_l2.weight = -3.0
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.12
    env_cfg.rewards.feet_slide.weight = -0.20
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.foot_behind_com_reward = RewTerm(
        func=foot_behind_com_reward,
        weight=1.25,
        params={
            "target_offset": 0.10,
            "std": 0.07,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_ahead_of_com_penalty = RewTerm(
        func=foot_ahead_of_com_l2,
        weight=-18.0,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.25,
            "speed_gate_width": 0.50,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty = RewTerm(
        func=foot_too_far_behind_com_l2,
        weight=-10.0,
        params={
            "max_offset": 0.22,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.no_foot_contact_penalty = RewTerm(
        func=no_foot_contact_l1,
        weight=-0.08,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.target_forward_lean = RewTerm(
        func=target_forward_lean_exp,
        weight=0.20,
        params={
            "target_pitch": math.radians(6.0),
            "std": math.radians(7.0),
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=-18.0,
        params={"upper_pitch": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-4.0,
        params={"lower_pitch": math.radians(-5.0), "asset_cfg": SceneEntityCfg("robot")},
    )


def _apply_fixed_roller_foot_behind_com_v2_tuning(env_cfg, *, variant: str = "b") -> None:
    """FootBehindCOM v2: stance propulsion reward centered on useful behind-COM contact."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.00)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.35
    env_cfg.rewards.forward_velocity_bonus.weight = 1.9
    env_cfg.rewards.flat_orientation_l2.weight = -6.8
    env_cfg.rewards.pitch_drift_l2.weight = -2.0
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.14
    env_cfg.rewards.feet_slide.weight = -0.18
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6

    variants = {
        "a": {
            "target_offset": 0.08,
            "offset_std": 0.055,
            "offset_weight": 2.4,
            "brake_weight": -30.0,
            "propulsion_weight": 0.8,
            "pitch_deg": 5.0,
            "pitch_weight": 0.18,
        },
        "b": {
            "target_offset": 0.12,
            "offset_std": 0.060,
            "offset_weight": 3.6,
            "brake_weight": -45.0,
            "propulsion_weight": 1.0,
            "pitch_deg": 6.0,
            "pitch_weight": 0.20,
        },
        "c": {
            "target_offset": 0.10,
            "offset_std": 0.065,
            "offset_weight": 2.5,
            "brake_weight": -32.0,
            "propulsion_weight": 3.0,
            "pitch_deg": 5.0,
            "pitch_weight": 0.16,
        },
    }
    cfg = variants[variant]
    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.good_foot_behind_com_reward = RewTerm(
        func=good_foot_behind_com_reward,
        weight=cfg["offset_weight"],
        params={
            "target_offset": cfg["target_offset"],
            "std": cfg["offset_std"],
            "contact_threshold": 1.0,
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.propulsion_phase_reward = RewTerm(
        func=propulsion_phase_reward,
        weight=cfg["propulsion_weight"],
        params={
            "target_offset": cfg["target_offset"],
            "offset_std": 0.08,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "relative_speed_scale": 1.5,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.braking_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=cfg["brake_weight"],
        params={
            "margin": 0.02,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.25,
            "speed_gate_width": 0.50,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty = RewTerm(
        func=foot_too_far_behind_com_l2,
        weight=-24.0,
        params={
            "max_offset": 0.25,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.no_foot_contact_penalty = RewTerm(
        func=no_foot_contact_l1,
        weight=-0.12,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.target_forward_lean = RewTerm(
        func=target_forward_lean_exp,
        weight=cfg["pitch_weight"],
        params={
            "target_pitch": math.radians(cfg["pitch_deg"]),
            "std": math.radians(7.0),
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=-24.0,
        params={"upper_pitch": math.radians(20.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-5.0,
        params={"lower_pitch": math.radians(-5.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.roll_upper_bound = RewTerm(
        func=roll_upper_bound_l2,
        weight=-16.0,
        params={"upper_roll": math.radians(15.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p55.weight = -650.0
    env_cfg.rewards.height_below_0p58.weight = -320.0


def _apply_fixed_roller_forward_lean_pose_bias_tuning(env_cfg, *, variant: str) -> None:
    """ForwardLeanPoseBias: make forward lean via root/default joint pose, with reward as guardrail."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    pose_cfgs = {
        "a": G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_A_CFG,
        "b": G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_B_CFG,
        "c": G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_C_CFG,
    }
    pose_targets = {
        "a": {"target_deg": 8.0, "foot_offset": 0.10, "foot_weight": 1.2},
        "b": {"target_deg": 10.0, "foot_offset": 0.12, "foot_weight": 1.5},
        "c": {"target_deg": 12.0, "foot_offset": 0.13, "foot_weight": 1.5},
    }
    cfg = pose_targets[variant]

    env_cfg.scene.robot = pose_cfgs[variant].replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.00)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    env_cfg.actions.joint_pos.scale = 0.65
    if hasattr(env_cfg.actions.joint_pos, "use_default_offset"):
        env_cfg.actions.joint_pos.use_default_offset = True

    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.35
    env_cfg.rewards.forward_velocity_bonus.weight = 1.9
    env_cfg.rewards.flat_orientation_l2.weight = -5.5
    env_cfg.rewards.pitch_drift_l2.weight = -1.0
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.14
    env_cfg.rewards.feet_slide.weight = -0.20
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.good_foot_behind_com_reward = RewTerm(
        func=good_foot_behind_com_reward,
        weight=cfg["foot_weight"],
        params={
            "target_offset": cfg["foot_offset"],
            "std": 0.075,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.braking_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=-28.0,
        params={
            "margin": 0.02,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.25,
            "speed_gate_width": 0.50,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty = RewTerm(
        func=foot_too_far_behind_com_l2,
        weight=-18.0,
        params={
            "max_offset": 0.25,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.no_foot_contact_penalty = RewTerm(
        func=no_foot_contact_l1,
        weight=-0.12,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.target_forward_lean = RewTerm(
        func=target_forward_lean_exp,
        weight=0.25,
        params={
            "target_pitch": math.radians(cfg["target_deg"]),
            "std": math.radians(7.0),
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=-28.0,
        params={"upper_pitch": math.radians(20.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-5.0,
        params={"lower_pitch": math.radians(-3.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.roll_upper_bound = RewTerm(
        func=roll_upper_bound_l2,
        weight=-18.0,
        params={"upper_roll": math.radians(15.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p55.weight = -750.0
    env_cfg.rewards.height_below_0p58.weight = -350.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.55


def _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(env_cfg, *, variant: str) -> None:
    """WeakForwardLeanPoseBias: supportable mild forward pose bias before training."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    pose_cfgs = {
        "a": G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_A_CFG,
        "b": G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_B_CFG,
        "c": G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_C_CFG,
    }
    pose_targets = {
        "a": {"target_deg": 3.0, "upper_deg": 14.0, "foot_offset": 0.06, "foot_weight": 0.8},
        "b": {"target_deg": 4.0, "upper_deg": 15.0, "foot_offset": 0.075, "foot_weight": 1.0},
        "c": {"target_deg": 5.0, "upper_deg": 16.0, "foot_offset": 0.09, "foot_weight": 1.1},
    }
    cfg = pose_targets[variant]

    env_cfg.scene.robot = pose_cfgs[variant].replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.00)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    env_cfg.actions.joint_pos.scale = 0.65
    if hasattr(env_cfg.actions.joint_pos, "use_default_offset"):
        env_cfg.actions.joint_pos.use_default_offset = True

    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.35
    env_cfg.rewards.forward_velocity_bonus.weight = 1.9
    env_cfg.rewards.flat_orientation_l2.weight = -5.8
    env_cfg.rewards.pitch_drift_l2.weight = -1.5
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.14
    env_cfg.rewards.feet_slide.weight = -0.20
    env_cfg.rewards.action_rate_l2.weight = -0.006
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.good_foot_behind_com_reward = RewTerm(
        func=good_foot_behind_com_reward,
        weight=cfg["foot_weight"],
        params={
            "target_offset": cfg["foot_offset"],
            "std": 0.075,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.braking_penalty = RewTerm(
        func=braking_foot_ahead_penalty_l2,
        weight=-24.0,
        params={
            "margin": 0.02,
            "contact_threshold": 1.0,
            "speed_gate_min": 0.25,
            "speed_gate_width": 0.50,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.foot_too_far_behind_com_penalty = RewTerm(
        func=foot_too_far_behind_com_l2,
        weight=-14.0,
        params={
            "max_offset": 0.25,
            "contact_threshold": 1.0,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.no_foot_contact_penalty = RewTerm(
        func=no_foot_contact_l1,
        weight=-0.12,
        params={
            "contact_threshold": 1.0,
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
            "contact_sensor_cfg": contact_sensor_cfg,
        },
    )
    env_cfg.rewards.target_forward_lean = RewTerm(
        func=target_forward_lean_exp,
        weight=0.18,
        params={
            "target_pitch": math.radians(cfg["target_deg"]),
            "std": math.radians(6.0),
            "speed_gate_min": 0.30,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=-24.0,
        params={"upper_pitch": math.radians(cfg["upper_deg"]), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-5.0,
        params={"lower_pitch": math.radians(-4.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.roll_upper_bound = RewTerm(
        func=roll_upper_bound_l2,
        weight=-18.0,
        params={"upper_roll": math.radians(15.0), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.height_below_0p55.weight = -750.0
    env_cfg.rewards.height_below_0p58.weight = -350.0
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.55


def _apply_fixed_roller_forward_lean_ablation_tuning(env_cfg, *, variant: str) -> None:
    """Forward-lean target ablation on top of Stage 2, with reduced speed range."""
    _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(env_cfg)

    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.35, 1.00)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.08, 0.08)
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)

    env_cfg.actions.joint_pos.scale = 0.65
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.35
    env_cfg.rewards.forward_velocity_bonus.weight = 1.9
    env_cfg.rewards.flat_orientation_l2.weight = -5.8
    env_cfg.rewards.pitch_drift_l2.weight = -4.0
    env_cfg.rewards.ang_vel_xy_l2.weight = -0.10
    env_cfg.rewards.feet_slide.weight = -0.20
    env_cfg.rewards.action_rate_l2.weight = -0.005
    env_cfg.rewards.dof_torques_l2.weight = -2.5e-6

    variants = {
        "a": {"target_deg": 3.0, "lean_weight": 0.35, "std_deg": 5.0, "upper_weight": -10.0, "upper_deg": 15.0},
        "b": {"target_deg": 5.0, "lean_weight": 0.65, "std_deg": 5.0, "upper_weight": -14.0, "upper_deg": 14.0},
        "c": {"target_deg": 7.0, "lean_weight": 0.75, "std_deg": 5.5, "upper_weight": -22.0, "upper_deg": 12.0},
    }
    cfg = variants[variant]
    target_pitch = math.radians(cfg["target_deg"])
    env_cfg.rewards.target_forward_lean = RewTerm(
        func=target_forward_lean_exp,
        weight=cfg["lean_weight"],
        params={
            "target_pitch": target_pitch,
            "std": math.radians(cfg["std_deg"]),
            "speed_gate_min": 0.35,
            "speed_gate_width": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.pitch_upper_bound = RewTerm(
        func=pitch_upper_bound_l2,
        weight=cfg["upper_weight"],
        params={"upper_pitch": math.radians(cfg["upper_deg"]), "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.pitch_backward_bound = RewTerm(
        func=pitch_backward_bound_l2,
        weight=-4.0,
        params={"lower_pitch": math.radians(-5.0), "asset_cfg": SceneEntityCfg("robot")},
    )



@configclass
class G1SphericalFeetFlatEnvCfg(G1FlatEnvCfg):
    """Legacy task name; the asset now contains fixed rubber roller feet."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = G1_SPHERICAL_FEET_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.rewards.feet_slide.weight = -0.15
        self.rewards.feet_air_time.weight = 0.6
        self.rewards.feet_air_time.params["threshold"] = 0.35


class G1SphericalFeetFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.robot = G1_SPHERICAL_FEET_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class G1FixedRollerFlatEnvCfg(G1FlatEnvCfg):
    """Fixed rubber roller feet G1 flat velocity task."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_velocity_tuning(self)


class G1FixedRollerFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_velocity_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerPhase1FlatEnvCfg(G1FlatEnvCfg):
    """Phase 1 fixed-roller G1 task: standing stability plus low-speed forward tracking."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_phase1_tuning(self)


class G1FixedRollerPhase1FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_phase1_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerPhase1RefineFlatEnvCfg(G1FlatEnvCfg):
    """Phase 1 refinement task for height-preserving low-speed fixed-roller locomotion."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_phase1_refine_tuning(self)


class G1FixedRollerPhase1RefineFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_phase1_refine_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerStandRefineH070MidFlatEnvCfg(G1FlatEnvCfg):
    """StandRefine H070, mid knee/ankle posture penalties."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_refine_tuning(self, target_height=0.70, knee_weight=-0.45, ankle_weight=-0.35)


@configclass
class G1FixedRollerStandRefineH072MidFlatEnvCfg(G1FlatEnvCfg):
    """StandRefine H072, mid knee/ankle posture penalties."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_refine_tuning(self, target_height=0.72, knee_weight=-0.45, ankle_weight=-0.35)


@configclass
class G1FixedRollerStandRefineH070StrongFlatEnvCfg(G1FlatEnvCfg):
    """StandRefine H070, strong knee/ankle posture penalties."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_refine_tuning(self, target_height=0.70, knee_weight=-0.70, ankle_weight=-0.55)


@configclass
class G1FixedRollerStandRefineH072StrongFlatEnvCfg(G1FlatEnvCfg):
    """StandRefine H072, strong knee/ankle posture penalties."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_refine_tuning(self, target_height=0.72, knee_weight=-0.70, ankle_weight=-0.55)


class G1FixedRollerStandRefineH070MidFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_stand_refine_tuning(self, target_height=0.70, knee_weight=-0.45, ankle_weight=-0.35)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerStandStillHeightRefineAFlatEnvCfg(G1FlatEnvCfg):
    """HeightRefine A: h=0.70, low=0.45, medium height/knee shaping."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_still_height_refine_tuning(
            self, low_base_height=0.45, shaping="medium", posture="medium"
        )


@configclass
class G1FixedRollerStandStillHeightRefineBFlatEnvCfg(G1FlatEnvCfg):
    """HeightRefine B: h=0.70, low=0.48, medium height/knee shaping."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_still_height_refine_tuning(
            self, low_base_height=0.48, shaping="medium", posture="medium"
        )


@configclass
class G1FixedRollerStandStillHeightRefineCFlatEnvCfg(G1FlatEnvCfg):
    """HeightRefine C: h=0.70, low=0.45, strong height/knee shaping."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_still_height_refine_tuning(
            self, low_base_height=0.45, shaping="strong", posture="strong"
        )


@configclass
class G1FixedRollerStandStillHeightRefineDFlatEnvCfg(G1FlatEnvCfg):
    """HeightRefine D: A env settings, reduced action scale/noise PPO cfg."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_still_height_refine_tuning(
            self, low_base_height=0.45, shaping="medium", posture="medium", action_scale=0.35
        )


class G1FixedRollerStandStillHeightRefineAFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_stand_still_height_refine_tuning(
            self, low_base_height=0.45, shaping="medium", posture="medium"
        )
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFullWalkFlatEnvCfg(G1FlatEnvCfg):
    """Full forward walking task for fixed rubber roller feet."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_full_walk_tuning(self)


class G1FixedRollerFullWalkFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_full_walk_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFullWalkActuatorFlatEnvCfg(G1FlatEnvCfg):
    """FullWalk actuator/action authority variant D."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_full_walk_actuator_tuning(self)


class G1FixedRollerFullWalkActuatorFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_full_walk_actuator_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFullWalkActuatorCurriculumFlatEnvCfg(G1FlatEnvCfg):
    """FullWalkActuator D variant with lower commands and stronger height survival shaping."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_full_walk_actuator_curriculum_tuning(self)


class G1FixedRollerFullWalkActuatorCurriculumFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_full_walk_actuator_curriculum_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerDistanceSpeedCurriculumFlatEnvCfg(G1FlatEnvCfg):
    """Distance/speed Stage 1 curriculum for extending the good FullWalkActuator gait."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_distance_speed_curriculum_tuning(self)


class G1FixedRollerDistanceSpeedCurriculumFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_distance_speed_curriculum_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerDistanceSpeedCurriculumStage2FlatEnvCfg(G1FlatEnvCfg):
    """Distance/speed Stage 2 curriculum, resumed from Stage 1 best checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(self)


class G1FixedRollerDistanceSpeedCurriculumStage2FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_distance_speed_curriculum_stage2_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerDynamicForwardPropulsionFlatEnvCfg(G1FlatEnvCfg):
    """Dynamic running-only forward lean and rear-foot propulsion task."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_dynamic_forward_propulsion_tuning(self)


class G1FixedRollerDynamicForwardPropulsionFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_dynamic_forward_propulsion_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerDistanceEnduranceFlatEnvCfg(G1FlatEnvCfg):
    """Distance endurance continuation from DynamicForwardPropulsion model_4500."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_distance_endurance_tuning(self)


class G1FixedRollerDistanceEnduranceFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_distance_endurance_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFastDistanceReachFlatEnvCfg(G1FlatEnvCfg):
    """Fast distance-reach continuation from DistanceEndurance model_5499."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_fast_distance_reach_tuning(self)


class G1FixedRollerFastDistanceReachFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_fast_distance_reach_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False



@configclass
class G1FixedRollerFastSprintV2FlatEnvCfg(G1FlatEnvCfg):
    """Fast 100m sprint task with weak lane discipline and strong contact guards."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_fast_sprint_v2_tuning(self)


@configclass
class G1FixedRollerFastSprintV2FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_fast_sprint_v2_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


@configclass
class G1FixedRollerFastSprintV2ArmGuardFlatEnvCfg(G1FlatEnvCfg):
    """FastSprintV2 with stronger non-contact arm interference guards."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_fast_sprint_v2_arm_guard_tuning(self)


@configclass
class G1FixedRollerFastSprintV2ArmGuardFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_fast_sprint_v2_arm_guard_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


@configclass
class G1FixedRollerSprintFormFlatEnvCfg(G1FlatEnvCfg):
    """Sprint-form continuation from FastDistanceReach model_5750."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_tuning(self)


class G1FixedRollerSprintFormFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_sprint_form_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False



@configclass
class G1FixedRollerCMURunImitationFlatEnvCfg(G1FlatEnvCfg):
    """CMU run-imitation task: Distance/FastDistance safety with soft CMU rhythm tracking."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_cmu_run_imitation_tuning(self)


class G1FixedRollerCMURunImitationFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_cmu_run_imitation_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerCMUPhaseUpperBodyFlatEnvCfg(G1FlatEnvCfg):
    """DistanceEndurance gait with weak inspected CMU upper-body phase targets only."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_tuning(self)


class G1FixedRollerCMUPhaseUpperBodyFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerCMUPhaseUpperBodyV2FlatEnvCfg(G1FlatEnvCfg):
    """G1-leg-phase synchronized task-space CMU upper-body style imitation."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_v2_tuning(self)


class G1FixedRollerCMUPhaseUpperBodyV2FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_v2_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerCMUResidualUpperBodyFlatEnvCfg(G1FlatEnvCfg):
    """DistanceEndurance gait with safe-gated residual CMU upper-body style only."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_cmu_residual_upper_body_tuning(self)


class G1FixedRollerCMUResidualUpperBodyFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_cmu_residual_upper_body_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerSprintFormV2WarmupFlatEnvCfg(G1FlatEnvCfg):
    """SprintFormV2 warmup: collect forward experience with softened height pressure."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_warmup_tuning(self)




@configclass
class G1FixedRollerCMUPhaseUpperBodyFlatEnvCfg(G1FlatEnvCfg):
    """DistanceEndurance gait with weak inspected CMU upper-body phase targets only."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_tuning(self)


class G1FixedRollerCMUPhaseUpperBodyFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_cmu_phase_upper_body_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

@configclass
class G1FixedRollerSprintFormV2WarmupFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_warmup_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


@configclass
class G1FixedRollerSprintFormV2FlatEnvCfg(G1FlatEnvCfg):
    """SprintFormV2: compact arms and straight sprint form from safe distance checkpoints."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_tuning(self)


@configclass
class G1FixedRollerSprintFormV2FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


@configclass
class G1FixedRollerSprintFormV2StraightFlatEnvCfg(G1FlatEnvCfg):
    """SprintFormV2Straight: V2 form with stronger y=0 lane tracking."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_straight_tuning(self)


@configclass
class G1FixedRollerSprintFormV2StraightFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_sprint_form_v2_straight_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


@configclass
class G1FixedRollerStraightLineGateFlatEnvCfg(G1FlatEnvCfg):
    """Straight-line gate task: suppress lateral/yaw drift before form shaping."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_straight_line_gate_tuning(self)


@configclass
class G1FixedRollerStraightLineGateFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_straight_line_gate_tuning(self)
        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5


class G1FixedRollerFootBehindCOMFlatEnvCfg(G1FlatEnvCfg):
    """Foot-behind-COM reward task for fixed roller running form."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_tuning(self)


class G1FixedRollerFootBehindCOMFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFootBehindCOMv2AFlatEnvCfg(G1FlatEnvCfg):
    """FootBehindCOM v2 A: moderate offset reward and braking penalty."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="a")


class G1FixedRollerFootBehindCOMv2AFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="a")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFootBehindCOMv2BFlatEnvCfg(G1FlatEnvCfg):
    """FootBehindCOM v2 B: stronger offset target and braking penalty."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="b")


class G1FixedRollerFootBehindCOMv2BFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="b")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerFootBehindCOMv2CFlatEnvCfg(G1FlatEnvCfg):
    """FootBehindCOM v2 C: propulsion-phase reward focused variant."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="c")


class G1FixedRollerFootBehindCOMv2CFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_foot_behind_com_v2_tuning(self, variant="c")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


# Unsuffixed v2 task defaults to the strong-offset B ablation requested as the primary v2 task.
G1FixedRollerFootBehindCOMv2FlatEnvCfg = G1FixedRollerFootBehindCOMv2BFlatEnvCfg
G1FixedRollerFootBehindCOMv2FlatEnvCfg_PLAY = G1FixedRollerFootBehindCOMv2BFlatEnvCfg_PLAY


@configclass
class G1FixedRollerForwardLeanPoseBiasAFlatEnvCfg(G1FlatEnvCfg):
    """ForwardLeanPoseBias A: +5 deg root pitch and mild default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="a")


class G1FixedRollerForwardLeanPoseBiasAFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="a")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerForwardLeanPoseBiasBFlatEnvCfg(G1FlatEnvCfg):
    """ForwardLeanPoseBias B: +8 deg root pitch and medium default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="b")


class G1FixedRollerForwardLeanPoseBiasBFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="b")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerForwardLeanPoseBiasCFlatEnvCfg(G1FlatEnvCfg):
    """ForwardLeanPoseBias C: +10 deg root pitch and strong default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="c")


class G1FixedRollerForwardLeanPoseBiasCFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_pose_bias_tuning(self, variant="c")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


# Unsuffixed ForwardLeanPoseBias defaults to B (+8 deg), the most likely useful bias.
G1FixedRollerForwardLeanPoseBiasFlatEnvCfg = G1FixedRollerForwardLeanPoseBiasBFlatEnvCfg
G1FixedRollerForwardLeanPoseBiasFlatEnvCfg_PLAY = G1FixedRollerForwardLeanPoseBiasBFlatEnvCfg_PLAY


@configclass
class G1FixedRollerWeakForwardLeanPoseBiasAFlatEnvCfg(G1FlatEnvCfg):
    """WeakForwardLeanPoseBias A: +2 deg root pitch and very mild default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="a")


class G1FixedRollerWeakForwardLeanPoseBiasAFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="a")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerWeakForwardLeanPoseBiasBFlatEnvCfg(G1FlatEnvCfg):
    """WeakForwardLeanPoseBias B: +3 deg root pitch and mild default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="b")


class G1FixedRollerWeakForwardLeanPoseBiasBFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="b")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerWeakForwardLeanPoseBiasCFlatEnvCfg(G1FlatEnvCfg):
    """WeakForwardLeanPoseBias C: +4 deg root pitch and mild-plus default leg pose bias."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="c")


class G1FixedRollerWeakForwardLeanPoseBiasCFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_weak_forward_lean_pose_bias_tuning(self, variant="c")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


# Unsuffixed WeakForwardLeanPoseBias defaults to B (+3 deg), the primary supportability candidate.
G1FixedRollerWeakForwardLeanPoseBiasFlatEnvCfg = G1FixedRollerWeakForwardLeanPoseBiasBFlatEnvCfg
G1FixedRollerWeakForwardLeanPoseBiasFlatEnvCfg_PLAY = G1FixedRollerWeakForwardLeanPoseBiasBFlatEnvCfg_PLAY


@configclass
class G1FixedRollerForwardLeanAblationAFlatEnvCfg(G1FlatEnvCfg):
    """Forward-lean ablation A: weak +3 deg target."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="a")


class G1FixedRollerForwardLeanAblationAFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="a")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerForwardLeanAblationBFlatEnvCfg(G1FlatEnvCfg):
    """Forward-lean ablation B: medium +5 deg target."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="b")


class G1FixedRollerForwardLeanAblationBFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="b")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerForwardLeanAblationCFlatEnvCfg(G1FlatEnvCfg):
    """Forward-lean ablation C: bounded +7 deg target."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="c")


class G1FixedRollerForwardLeanAblationCFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_forward_lean_ablation_tuning(self, variant="c")
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False


@configclass
class G1FixedRollerStandStillFlatEnvCfg(G1FlatEnvCfg):
    """Zero-command standing stabilization task for fixed roller feet."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_stand_still_tuning(self)


class G1FixedRollerStandStillFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_stand_still_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False




def _cmu_upper_target_velocity_from_phase(
    env,
    key: str,
    phase: torch.Tensor,
    target_path: str | None,
    asset_cfg: SceneEntityCfg,
    delta_phase: float = 0.01,
) -> torch.Tensor | None:
    prev = _cmu_upper_target_profile_from_phase(env, key, torch.remainder(phase - delta_phase, 1.0), target_path, asset_cfg)
    nxt = _cmu_upper_target_profile_from_phase(env, key, torch.remainder(phase + delta_phase, 1.0), target_path, asset_cfg)
    if prev is None or nxt is None:
        return None
    return (nxt - prev) / max(2.0 * delta_phase, 1.0e-6)


def cmu_shoulder_pitch_velocity_tracking_reward(
    env,
    phase_offset: float = 0.5,
    target_path: str | None = None,
    min_speed: float = 0.45,
    sign_std: float = 0.85,
    target_velocity_scale: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward safe shoulder-pitch fore/aft velocity phase, not static joint-angle tracking."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch")
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lt = _cmu_upper_target_velocity_from_phase(env, "left_shoulder_pitch_joint", phase, target_path, asset_cfg)
    rt = _cmu_upper_target_velocity_from_phase(env, "right_shoulder_pitch_joint", phase, target_path, asset_cfg)
    if lt is None or rt is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    lv = _mean_joint_value(robot, left_ids, "joint_vel")
    rv = _mean_joint_value(robot, right_ids, "joint_vel")
    actual = torch.tanh((lv - rv) / 4.0)
    target = torch.tanh((lt - rt) / max(target_velocity_scale, 1.0e-6))
    activity = torch.clamp((torch.abs(lv) + torch.abs(rv)) / 5.0, min=0.0, max=1.0)
    safe_gate = safe_arm_mask_reward(env, asset_cfg=asset_cfg)
    return safe_gate * _speed_gate(robot, min_speed) * activity * torch.exp(-torch.square((actual - target) / max(sign_std, 1.0e-6)))


def arm_swing_compact_amplitude_reward(
    env,
    min_speed: float = 0.45,
    min_pitch_delta: float = 0.20,
    max_pitch_abs: float = 1.35,
    target_hand_rel_x: float = 0.20,
    std: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Encourage compact fore/aft arm movement while avoiding static arms and over-large swings."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch")
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    lp = _mean_joint_value(robot, left_ids, "joint_pos")
    rp = _mean_joint_value(robot, right_ids, "joint_pos")
    pitch_delta = torch.abs(lp - rp)
    not_static = torch.clamp(pitch_delta / max(min_pitch_delta, 1.0e-6), min=0.0, max=1.0)
    within = torch.exp(-torch.square(torch.clamp(torch.maximum(torch.abs(lp), torch.abs(rp)) - max_pitch_abs, min=0.0) / 0.25))
    pts = _arm_guard_points(robot)
    torso = pts["torso"]
    hand_rel = 0.5 * (torch.abs(pts["left_hand"][:, 0] - torso[:, 0]) + torch.abs(pts["right_hand"][:, 0] - torso[:, 0]))
    hand_score = torch.exp(-torch.square((hand_rel - target_hand_rel_x) / max(std, 1.0e-6)))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * not_static * within * hand_score


def elbow_bend_stability_reward(
    env,
    min_speed: float = 0.35,
    target_bend: float = 0.85,
    min_bend: float = 0.18,
    max_bend: float = 1.65,
    std: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Keep elbows naturally bent while letting shoulder pitch provide the swing rhythm."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, "elbow")
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    bend = torch.abs(robot.data.joint_pos[:, ids])
    in_range = ((bend > min_bend) & (bend < max_bend)).float().mean(dim=1)
    mean_bend = bend.mean(dim=1)
    vel = torch.abs(robot.data.joint_vel[:, ids]).mean(dim=1)
    calm = torch.exp(-torch.square(torch.clamp(vel - 5.0, min=0.0) / 2.5))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * in_range * calm * torch.exp(-torch.square((mean_bend - target_bend) / max(std, 1.0e-6)))


def elbow_flexion_velocity_phase_reward(
    env,
    phase_offset: float = 0.5,
    target_path: str | None = None,
    min_speed: float = 0.45,
    sign_std: float = 0.80,
    target_velocity_scale: float = 5.0,
    actual_velocity_scale: float = 4.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward small elbow flexion rhythm phase without matching absolute CMU elbow angles."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "elbow", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "elbow", "pitch")
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lt = _cmu_upper_target_velocity_from_phase(env, "left_elbow_pitch_joint", phase, target_path, asset_cfg)
    rt = _cmu_upper_target_velocity_from_phase(env, "right_elbow_pitch_joint", phase, target_path, asset_cfg)
    if lt is None or rt is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    lv = _mean_joint_value(robot, left_ids, "joint_vel")
    rv = _mean_joint_value(robot, right_ids, "joint_vel")
    actual = torch.tanh((lv - rv) / max(actual_velocity_scale, 1.0e-6))
    target = torch.tanh((lt - rt) / max(target_velocity_scale, 1.0e-6))
    activity = torch.clamp((torch.abs(lv) + torch.abs(rv)) / 2.4, min=0.0, max=1.0)
    safe_gate = safe_arm_mask_reward(env, asset_cfg=asset_cfg)
    return safe_gate * _speed_gate(robot, min_speed) * activity * torch.exp(-torch.square((actual - target) / max(sign_std, 1.0e-6)))


def elbow_amplitude_band_reward(
    env,
    min_speed: float = 0.45,
    target_velocity: float = 0.75,
    max_velocity: float = 2.4,
    min_bend: float = 0.35,
    max_bend: float = 1.30,
    std: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Allow a modest elbow rhythm while discouraging both frozen and flailing elbows."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, "elbow", "pitch")
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    bend = torch.abs(robot.data.joint_pos[:, ids])
    vel = torch.abs(robot.data.joint_vel[:, ids]).mean(dim=1)
    active = torch.clamp(vel / max(target_velocity, 1.0e-6), min=0.0, max=1.0)
    too_fast = torch.exp(-torch.square(torch.clamp(vel - max_velocity, min=0.0) / max(std, 1.0e-6)))
    in_range = ((bend > min_bend) & (bend < max_bend)).float().mean(dim=1)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * active * too_fast * in_range


def elbow_range_guard_reward(
    env,
    min_bend: float = 0.25,
    max_bend: float = 1.45,
    default_bend: float = 0.87,
    default_std: float = 0.55,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Keep elbow pitch inside a compact, safe band near the G1 default bend."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, "elbow", "pitch")
    if not ids:
        return torch.ones(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    bend = torch.abs(robot.data.joint_pos[:, ids])
    in_range = ((bend > min_bend) & (bend < max_bend)).float().mean(dim=1)
    mean_bend = bend.mean(dim=1)
    near_default = torch.exp(-torch.square((mean_bend - default_bend) / max(default_std, 1.0e-6)))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * in_range * near_default


def shoulder_pitch_small_rhythm_reward(
    env,
    phase_offset: float = 0.5,
    target_path: str | None = None,
    min_speed: float = 0.45,
    max_pitch_abs: float = 0.95,
    sign_std: float = 1.10,
    target_velocity_scale: float = 7.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Very weak shoulder-pitch timing aid gated by a compact shoulder amplitude."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch")
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_leg_phase(env, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lt = _cmu_upper_target_velocity_from_phase(env, "left_shoulder_pitch_joint", phase, target_path, asset_cfg)
    rt = _cmu_upper_target_velocity_from_phase(env, "right_shoulder_pitch_joint", phase, target_path, asset_cfg)
    if lt is None or rt is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    lp = _mean_joint_value(robot, left_ids, "joint_pos")
    rp = _mean_joint_value(robot, right_ids, "joint_pos")
    lv = _mean_joint_value(robot, left_ids, "joint_vel")
    rv = _mean_joint_value(robot, right_ids, "joint_vel")
    compact = torch.exp(-torch.square(torch.clamp(torch.maximum(torch.abs(lp), torch.abs(rp)) - max_pitch_abs, min=0.0) / 0.20))
    actual = torch.tanh((lv - rv) / 5.0)
    target = torch.tanh((lt - rt) / max(target_velocity_scale, 1.0e-6))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * compact * torch.exp(-torch.square((actual - target) / max(sign_std, 1.0e-6)))


def arm_leg_phase_weak_velocity_reward(
    env,
    min_speed: float = 0.45,
    std: float = 0.95,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Weakly align opposite-arm shoulder pitch velocity with G1 leg oscillator."""
    robot = env.scene[asset_cfg.name]
    lv = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch"), "joint_vel")
    rv = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch"), "joint_vel")
    lhip = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "left", "hip", "pitch"), "joint_vel")
    rhip = _mean_joint_value(robot, _ids_with_tokens(robot.joint_names, "right", "hip", "pitch"), "joint_vel")
    actual = torch.tanh((lv - rv) / 4.0)
    leg = torch.tanh((rhip - lhip) / 4.0)
    activity = torch.clamp((torch.abs(lv) + torch.abs(rv)) / 5.0, min=0.0, max=1.0)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * activity * torch.exp(-torch.square((actual - leg) / max(std, 1.0e-6)))


def _apply_fixed_roller_arm_swing_rhythm_tuning(env_cfg) -> None:
    """ArmSwingRhythm: keep DistanceEndurance gait, add safe shoulder-pitch velocity rhythm."""
    _apply_fixed_roller_distance_endurance_tuning(env_cfg)

    env_cfg.episode_length_s = 12.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.50, 1.25)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (-0.05, 0.05)
    env_cfg.commands.base_velocity.heading_command = False
    if hasattr(env_cfg.commands.base_velocity.ranges, "heading"):
        env_cfg.commands.base_velocity.ranges.heading = (0.0, 0.0)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (6.0, 10.0)

    phase_offset = float(os.environ.get("G1_CMU_PHASE_OFFSET", "0.5"))
    target_path = os.environ.get("G1_CMU_UPPER_BODY_TARGETS", _DEFAULT_CMU_UPPER_TARGETS_PATH)

    # Preserve the running task as the main objective.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.65
    env_cfg.rewards.forward_velocity_bonus.weight = 2.10
    env_cfg.rewards.forward_progress.weight = 21.0
    env_cfg.rewards.rear_stance_reward.weight = 2.10
    env_cfg.rewards.propulsion_reward.weight = 1.85
    env_cfg.rewards.braking_penalty.weight = -46.0
    env_cfg.rewards.joint_deviation_arms.weight = -0.035
    env_cfg.rewards.action_rate_l2.weight = -0.005
    env_cfg.rewards.joint_vel_l2.weight = -0.00005

    env_cfg.rewards.lateral_velocity_penalty = RewTerm(func=lateral_velocity_l2, weight=-0.08, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.lateral_drift_penalty = RewTerm(func=lateral_drift_l2, weight=-0.0008, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.yaw_rate_penalty = RewTerm(func=yaw_rate_l2, weight=-0.020, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.yaw_drift_penalty = RewTerm(func=yaw_drift_l2, weight=-0.070, params={"asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.path_straightness = RewTerm(func=path_straightness_reward, weight=0.05, params={"lateral_ratio_std": 0.09, "speed_gate_min": 0.55, "speed_gate_width": 0.50, "asset_cfg": SceneEntityCfg("robot")})

    env_cfg.rewards.good_low_forward_lean = RewTerm(func=good_low_forward_lean_bonus, weight=0.20, params={"low_height": 0.58, "min_speed": 0.85, "max_pitch": math.radians(24.0), "max_roll": math.radians(18.0), "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.bad_low_collapse = RewTerm(func=bad_low_collapse_l2, weight=-58.0, params={"low_height": 0.52, "min_speed": 0.65, "max_pitch": math.radians(25.0), "max_roll": math.radians(22.0), "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.terminations.low_base_height.params["minimum_height"] = 0.42
    env_cfg.terminations.bad_base_orientation.params["limit_angle"] = math.radians(75.0)

    for name in (
        "cmu_root_speed_profile", "cmu_torso_rhythm", "cmu_shoulder_rhythm", "cmu_elbow_rhythm",
        "cmu_hip_rhythm", "cmu_knee_rhythm", "cmu_arm_leg_antiphase", "cmu_upper_left_shoulder_pitch",
        "cmu_upper_right_shoulder_pitch", "cmu_upper_left_elbow_pitch", "cmu_upper_right_elbow_pitch",
        "cmu_upper_shoulder_phase", "cmu_upper_elbow_phase", "cmu_upper_arm_leg_antiphase",
        "cmu_residual_left_shoulder_pitch", "cmu_residual_right_shoulder_pitch", "cmu_residual_left_elbow_pitch",
        "cmu_residual_right_elbow_pitch", "cmu_residual_shoulder_phase", "cmu_residual_elbow_phase",
        "cmu_residual_arm_leg_antiphase", "cmu_v2_hand_relative_trajectory", "cmu_v2_elbow_bend_range",
        "cmu_v2_arm_compact_sprint_posture", "cmu_v2_arm_leg_phase", "cmu_v2_style_similarity",
        "arm_swing_amplitude", "arm_anti_phase", "arm_leg_rhythm_reward", "arm_compactness_reward",
        "swing_foot_forward_reach", "stride_length", "stride_frequency", "stance_width_target",
    ):
        if hasattr(env_cfg.rewards, name):
            setattr(env_cfg.rewards, name, None)

    contact_sensor_cfg = SceneEntityCfg("contact_forces")
    env_cfg.rewards.safe_arm_mask = RewTerm(func=safe_arm_mask_reward, weight=0.05, params={"min_hand_torso_distance": 0.20, "min_elbow_torso_distance": 0.16, "min_hand_leg_distance": 0.17, "center_margin": 0.065, "right_front_margin": 0.030, "right_inward_margin": 0.012, "contact_threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg})
    env_cfg.rewards.arm_crossing_penalty = RewTerm(func=arm_crossing_l2, weight=-46.0, params={"center_margin": 0.060, "min_hand_separation": 0.19, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_leg_proximity_penalty = RewTerm(func=arm_leg_proximity_l2, weight=-34.0, params={"min_distance": 0.16, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.right_arm_front_of_torso_penalty = RewTerm(func=right_arm_front_of_torso_l2, weight=-86.0, params={"front_margin": 0.030, "inward_margin": 0.012, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_cross_midline_penalty = RewTerm(func=arm_cross_midline_l2, weight=-50.0, params={"center_margin": 0.060, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.hand_torso_proximity_penalty = RewTerm(func=hand_torso_proximity_l2, weight=-64.0, params={"min_distance": 0.19, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.hand_leg_proximity_penalty = RewTerm(func=hand_leg_proximity_l2, weight=-42.0, params={"min_distance": 0.17, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_ground_contact_penalty = RewTerm(func=arm_ground_contact_l1, weight=-72.0, params={"threshold": 1.0, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg})
    env_cfg.rewards.arm_excess_penalty = RewTerm(func=arm_excess_l2, weight=-0.14, params={"max_shoulder_pitch": 1.40, "max_shoulder_roll": 0.48, "max_shoulder_yaw": 0.62, "max_shoulder_vel": 8.0, "min_elbow_bend": 0.14, "max_elbow_bend": 1.85, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.foot_crossing_penalty = RewTerm(func=foot_crossing_l2, weight=-6.0, params={"margin": 0.03, "asset_cfg": SceneEntityCfg("robot"), "contact_sensor_cfg": contact_sensor_cfg})
    env_cfg.rewards.knee_inward_penalty = RewTerm(func=knee_inward_l2, weight=-2.0, params={"margin": 0.02, "asset_cfg": SceneEntityCfg("robot")})

    # Explicit, safe arm-swing rhythm terms. These are small compared with forward/task reward.
    env_cfg.rewards.cmu_shoulder_pitch_velocity_tracking = RewTerm(func=cmu_shoulder_pitch_velocity_tracking_reward, weight=0.24, params={"phase_offset": phase_offset, "target_path": target_path, "min_speed": 0.45, "sign_std": 0.80, "target_velocity_scale": 5.0, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_swing_compact_amplitude = RewTerm(func=arm_swing_compact_amplitude_reward, weight=0.14, params={"min_speed": 0.45, "min_pitch_delta": 0.18, "max_pitch_abs": 1.35, "target_hand_rel_x": 0.21, "std": 0.32, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.elbow_bend_stability = RewTerm(func=elbow_bend_stability_reward, weight=0.10, params={"min_speed": 0.35, "target_bend": 0.85, "min_bend": 0.18, "max_bend": 1.65, "std": 0.60, "asset_cfg": SceneEntityCfg("robot")})
    env_cfg.rewards.arm_leg_phase_weak_velocity = RewTerm(func=arm_leg_phase_weak_velocity_reward, weight=0.08, params={"min_speed": 0.45, "std": 0.95, "asset_cfg": SceneEntityCfg("robot")})

    env_cfg.terminations.arm_ground_contact = DoneTerm(
        func=base_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_shoulder_.*", ".*_elbow_.*", ".*_palm_link", ".*_(zero|one|two|three|four|five|six)_link"]), "threshold": 1.0},
    )


@configclass
class G1FixedRollerArmSwingRhythmFlatEnvCfg(G1FlatEnvCfg):
    """ArmSwingRhythm: DistanceEndurance gait with explicit safe fore/aft arm rhythm."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_arm_swing_rhythm_tuning(self)


class G1FixedRollerArmSwingRhythmFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_arm_swing_rhythm_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False



def _apply_fixed_roller_elbow_rhythm_v2_tuning(env_cfg) -> None:
    """ElbowRhythmV2: preserve DistanceEndurance running while adding small safe elbow rhythm."""
    _apply_fixed_roller_arm_swing_rhythm_tuning(env_cfg)

    phase_offset = float(os.environ.get("G1_CMU_PHASE_OFFSET", "0.5"))
    target_path = os.environ.get("G1_CMU_UPPER_BODY_TARGETS", _DEFAULT_CMU_UPPER_TARGETS_PATH)

    # Keep the locomotion task dominant and avoid large shoulder-driven arm swing.
    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.80
    env_cfg.rewards.forward_velocity_bonus.weight = 2.20
    env_cfg.rewards.forward_progress.weight = 22.0
    env_cfg.rewards.rear_stance_reward.weight = 2.15
    env_cfg.rewards.propulsion_reward.weight = 1.90
    env_cfg.rewards.braking_penalty.weight = -48.0
    env_cfg.rewards.path_straightness.weight = 0.07
    env_cfg.rewards.good_low_forward_lean.weight = 0.22

    # Let small elbow motion survive regularization, but keep whole-arm flailing expensive.
    env_cfg.rewards.joint_deviation_arms.weight = -0.020
    env_cfg.rewards.action_rate_l2.weight = -0.0035
    env_cfg.rewards.joint_vel_l2.weight = -0.000035
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.16,
        params={
            "max_shoulder_pitch": 1.05,
            "max_shoulder_roll": 0.45,
            "max_shoulder_yaw": 0.56,
            "max_shoulder_vel": 5.4,
            "min_elbow_bend": 0.18,
            "max_elbow_bend": 1.55,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Remove shoulder-amplitude incentives from ArmSwingRhythm; only a tiny timing aid remains.
    env_cfg.rewards.cmu_shoulder_pitch_velocity_tracking = None
    env_cfg.rewards.arm_swing_compact_amplitude = None
    env_cfg.rewards.arm_leg_phase_weak_velocity = None
    env_cfg.rewards.elbow_bend_stability = None

    env_cfg.rewards.elbow_flexion_velocity_phase = RewTerm(
        func=elbow_flexion_velocity_phase_reward,
        weight=0.16,
        params={
            "phase_offset": phase_offset,
            "target_path": target_path,
            "min_speed": 0.45,
            "sign_std": 0.85,
            "target_velocity_scale": 5.5,
            "actual_velocity_scale": 3.2,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.elbow_amplitude_band = RewTerm(
        func=elbow_amplitude_band_reward,
        weight=0.10,
        params={
            "min_speed": 0.45,
            "target_velocity": 0.65,
            "max_velocity": 2.1,
            "min_bend": 0.35,
            "max_bend": 1.28,
            "std": 0.42,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    env_cfg.rewards.elbow_range_guard = RewTerm(
        func=elbow_range_guard_reward,
        weight=0.08,
        params={"min_bend": 0.24, "max_bend": 1.42, "default_bend": 0.87, "default_std": 0.52, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.shoulder_pitch_small_rhythm = RewTerm(
        func=shoulder_pitch_small_rhythm_reward,
        weight=0.035,
        params={
            "phase_offset": phase_offset,
            "target_path": target_path,
            "min_speed": 0.45,
            "max_pitch_abs": 0.92,
            "sign_std": 1.15,
            "target_velocity_scale": 7.5,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


@configclass
class G1FixedRollerElbowRhythmV2FlatEnvCfg(G1FlatEnvCfg):
    """ElbowRhythmV2: DistanceEndurance gait with a small, safe elbow flexion rhythm."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_elbow_rhythm_v2_tuning(self)


class G1FixedRollerElbowRhythmV2FlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_elbow_rhythm_v2_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False



_LEG_PHASE_UPPER_TABLE_CACHE: dict[str, dict[str, torch.Tensor]] = {}
_DEFAULT_LEG_PHASE_UPPER_TABLE_PATH = "/workspace/projects/g1_spherical_feet/data/cmu_mocap_processed/selected_v2/leg_phase_upper_body_table.npz"


def _leg_phase_upper_table(env, table_path: str | None) -> dict[str, torch.Tensor]:
    path = table_path or os.environ.get("G1_CMU_LEG_PHASE_UPPER_BODY_TABLE", _DEFAULT_LEG_PHASE_UPPER_TABLE_PATH)
    key = f"{path}:{env.device}"
    cached = _LEG_PHASE_UPPER_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    data = np.load(path)
    out: dict[str, torch.Tensor] = {}
    for name in data.files:
        arr = data[name]
        if arr.dtype.kind in ("f", "i", "u", "b"):
            out[name] = torch.as_tensor(arr, dtype=torch.float32, device=env.device)
    _LEG_PHASE_UPPER_TABLE_CACHE[key] = out
    return out


def _g1_foot_leg_phase(
    env,
    scale: float = 0.55,
    phase_offset: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Estimate upper-body style phase from the actual G1 right-vs-left foot x positions."""
    robot = env.scene[asset_cfg.name]
    left_ids, right_ids = _foot_body_ids(robot)
    if not left_ids or not right_ids:
        return torch.full((robot.data.root_pos_w.shape[0],), 0.5, device=robot.data.root_pos_w.device)
    left = _mean_body_pos(robot, left_ids)
    right = _mean_body_pos(robot, right_ids)
    root_x = robot.data.root_pos_w[:, 0]
    left_x_rel = left[:, 0] - root_x
    right_x_rel = right[:, 0] - root_x
    phase = 0.5 + 0.5 * torch.tanh((right_x_rel - left_x_rel) / max(scale, 1.0e-6))
    return torch.remainder(torch.clamp(phase, 0.0, 1.0) + phase_offset, 1.0)


def _leg_phase_upper_profile_from_phase(
    env,
    key: str,
    phase: torch.Tensor,
    table_path: str | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor | None:
    table = _leg_phase_upper_table(env, table_path)
    if key not in table:
        return None
    profile = table[key]
    if profile.ndim != 1 or profile.numel() < 2:
        return None
    phase = torch.clamp(phase.to(profile.device), 0.0, 1.0)
    pos = phase * float(profile.numel() - 1)
    i0 = torch.floor(pos).long().clamp(0, profile.numel() - 1)
    i1 = torch.clamp(i0 + 1, max=profile.numel() - 1)
    frac = pos - i0.float()
    return profile[i0] * (1.0 - frac) + profile[i1] * frac


def _leg_phase_upper_velocity_from_phase(
    env,
    key: str,
    phase: torch.Tensor,
    table_path: str | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    delta_phase: float = 0.02,
) -> torch.Tensor | None:
    prev = _leg_phase_upper_profile_from_phase(env, key, torch.clamp(phase - delta_phase, 0.0, 1.0), table_path, asset_cfg)
    nxt = _leg_phase_upper_profile_from_phase(env, key, torch.clamp(phase + delta_phase, 0.0, 1.0), table_path, asset_cfg)
    if prev is None or nxt is None:
        return None
    return (nxt - prev) / max(2.0 * delta_phase, 1.0e-6)


def leg_phase_upper_joint_target_reward(
    env,
    joint_name: str,
    table_key: str,
    table_path: str | None = None,
    phase_scale: float = 0.55,
    phase_offset: float = 0.0,
    amplitude_scale: float = 0.45,
    std: float = 0.28,
    min_speed: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Track a weak upper-body joint target looked up by actual G1 foot phase."""
    robot = env.scene[asset_cfg.name]
    ids = _ids_with_tokens(robot.joint_names, *joint_name.split("_"))
    if not ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_foot_leg_phase(env, scale=phase_scale, phase_offset=phase_offset, asset_cfg=asset_cfg)
    raw = _leg_phase_upper_profile_from_phase(env, table_key, phase, table_path, asset_cfg)
    if raw is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    actual = _mean_joint_value(robot, ids, "joint_pos")
    default = _joint_default_pos(robot, ids[0])
    table = _leg_phase_upper_table(env, table_path)
    profile_mean = table[table_key].mean() if table_key in table else raw.mean()
    # Track only the phase-conditioned residual; avoid freezing the arm at a CMU absolute-pose mean.
    target = default + amplitude_scale * (raw - profile_mean)
    if hasattr(robot.data, "soft_joint_pos_limits"):
        lo = robot.data.soft_joint_pos_limits[:, ids[0], 0]
        hi = robot.data.soft_joint_pos_limits[:, ids[0], 1]
        target = torch.clamp(target, lo + 0.03, hi - 0.03)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual - target) / max(std, 1.0e-6)))


def leg_phase_upper_lr_phase_reward(
    env,
    left_joint_name: str,
    right_joint_name: str,
    left_table_key: str,
    right_table_key: str,
    table_path: str | None = None,
    phase_scale: float = 0.55,
    phase_offset: float = 0.0,
    amplitude_scale: float = 0.50,
    std: float = 0.85,
    min_speed: float = 0.45,
    target_scale: float = 0.35,
    actual_scale: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Match left/right upper-body relationship, conditioned only on G1 leg phase."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, *left_joint_name.split("_"))
    right_ids = _ids_with_tokens(robot.joint_names, *right_joint_name.split("_"))
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_foot_leg_phase(env, scale=phase_scale, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lt = _leg_phase_upper_profile_from_phase(env, left_table_key, phase, table_path, asset_cfg)
    rt = _leg_phase_upper_profile_from_phase(env, right_table_key, phase, table_path, asset_cfg)
    if lt is None or rt is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    l_actual = _mean_joint_value(robot, left_ids, "joint_pos") - _joint_default_pos(robot, left_ids[0])
    r_actual = _mean_joint_value(robot, right_ids, "joint_pos") - _joint_default_pos(robot, right_ids[0])
    table = _leg_phase_upper_table(env, table_path)
    l_mean = table[left_table_key].mean() if left_table_key in table else lt.mean()
    r_mean = table[right_table_key].mean() if right_table_key in table else rt.mean()
    l_target = amplitude_scale * (lt - l_mean)
    r_target = amplitude_scale * (rt - r_mean)
    actual = torch.tanh((l_actual - r_actual) / max(actual_scale, 1.0e-6))
    target = torch.tanh((l_target - r_target) / max(target_scale, 1.0e-6))
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual - target) / max(std, 1.0e-6)))


def leg_phase_upper_velocity_sign_reward(
    env,
    left_joint_name: str,
    right_joint_name: str,
    left_table_key: str,
    right_table_key: str,
    table_path: str | None = None,
    phase_scale: float = 0.55,
    phase_offset: float = 0.0,
    std: float = 0.90,
    min_speed: float = 0.45,
    target_velocity_scale: float = 4.5,
    actual_velocity_scale: float = 3.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Use the table only for velocity sign/phase so angle imitation stays weak."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, *left_joint_name.split("_"))
    right_ids = _ids_with_tokens(robot.joint_names, *right_joint_name.split("_"))
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_foot_leg_phase(env, scale=phase_scale, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lv_t = _leg_phase_upper_velocity_from_phase(env, left_table_key, phase, table_path, asset_cfg)
    rv_t = _leg_phase_upper_velocity_from_phase(env, right_table_key, phase, table_path, asset_cfg)
    if lv_t is None or rv_t is None:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    lv = _mean_joint_value(robot, left_ids, "joint_vel")
    rv = _mean_joint_value(robot, right_ids, "joint_vel")
    actual = torch.tanh((lv - rv) / max(actual_velocity_scale, 1.0e-6))
    target = torch.tanh((lv_t - rv_t) / max(target_velocity_scale, 1.0e-6))
    activity = torch.clamp((torch.abs(lv) + torch.abs(rv)) / 2.4, min=0.0, max=1.0)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * activity * torch.exp(-torch.square((actual - target) / max(std, 1.0e-6)))


def leg_phase_arm_leg_antiphase_reward(
    env,
    table_path: str | None = None,
    phase_scale: float = 0.55,
    phase_offset: float = 0.0,
    min_speed: float = 0.45,
    std: float = 0.90,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Prefer the table's left/right shoulder relation for opposite-arm/leg timing."""
    robot = env.scene[asset_cfg.name]
    left_ids = _ids_with_tokens(robot.joint_names, "left", "shoulder", "pitch")
    right_ids = _ids_with_tokens(robot.joint_names, "right", "shoulder", "pitch")
    if not left_ids or not right_ids:
        return torch.zeros(robot.data.root_pos_w.shape[0], device=robot.data.root_pos_w.device)
    phase = _g1_foot_leg_phase(env, scale=phase_scale, phase_offset=phase_offset, asset_cfg=asset_cfg)
    lt = _leg_phase_upper_profile_from_phase(env, "left_shoulder_pitch_joint", phase, table_path, asset_cfg)
    rt = _leg_phase_upper_profile_from_phase(env, "right_shoulder_pitch_joint", phase, table_path, asset_cfg)
    if lt is None or rt is None:
        target = 2.0 * phase - 1.0
    else:
        table = _leg_phase_upper_table(env, table_path)
        lt = lt - (table["left_shoulder_pitch_joint"].mean() if "left_shoulder_pitch_joint" in table else lt.mean())
        rt = rt - (table["right_shoulder_pitch_joint"].mean() if "right_shoulder_pitch_joint" in table else rt.mean())
        target = torch.tanh((lt - rt) / 0.18)
    actual = torch.tanh((_mean_joint_value(robot, left_ids, "joint_pos") - _mean_joint_value(robot, right_ids, "joint_pos")) / 0.35)
    return safe_arm_mask_reward(env, asset_cfg=asset_cfg) * _speed_gate(robot, min_speed) * torch.exp(-torch.square((actual - target) / max(std, 1.0e-6)))


def _apply_fixed_roller_leg_phase_upper_body_tuning(env_cfg) -> None:
    """LegPhaseUpperBody: condition weak CMU upper-body style on actual G1 foot phase only."""
    _apply_fixed_roller_elbow_rhythm_v2_tuning(env_cfg)

    table_path = os.environ.get("G1_CMU_LEG_PHASE_UPPER_BODY_TABLE", _DEFAULT_LEG_PHASE_UPPER_TABLE_PATH)
    phase_offset = float(os.environ.get("G1_LEG_PHASE_UPPER_BODY_PHASE_OFFSET", "0.0"))
    phase_scale = float(os.environ.get("G1_LEG_PHASE_UPPER_BODY_PHASE_SCALE", "0.55"))

    env_cfg.rewards.track_lin_vel_xy_exp.weight = 3.90
    env_cfg.rewards.forward_velocity_bonus.weight = 2.25
    env_cfg.rewards.forward_progress.weight = 23.0
    env_cfg.rewards.rear_stance_reward.weight = 2.20
    env_cfg.rewards.propulsion_reward.weight = 1.95
    env_cfg.rewards.braking_penalty.weight = -50.0
    env_cfg.rewards.path_straightness.weight = 0.08
    env_cfg.rewards.good_low_forward_lean.weight = 0.23

    env_cfg.rewards.joint_deviation_arms.weight = -0.018
    env_cfg.rewards.action_rate_l2.weight = -0.0032
    env_cfg.rewards.joint_vel_l2.weight = -0.00003
    env_cfg.rewards.arm_excess_penalty = RewTerm(
        func=arm_excess_l2,
        weight=-0.18,
        params={
            "max_shoulder_pitch": 0.98,
            "max_shoulder_roll": 0.42,
            "max_shoulder_yaw": 0.52,
            "max_shoulder_vel": 5.2,
            "min_elbow_bend": 0.18,
            "max_elbow_bend": 1.48,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    for name in (
        "cmu_shoulder_pitch_velocity_tracking", "arm_swing_compact_amplitude", "arm_leg_phase_weak_velocity",
        "elbow_flexion_velocity_phase", "elbow_amplitude_band", "shoulder_pitch_small_rhythm",
        "cmu_upper_left_shoulder_pitch", "cmu_upper_right_shoulder_pitch", "cmu_upper_left_elbow_pitch",
        "cmu_upper_right_elbow_pitch", "cmu_upper_shoulder_phase", "cmu_upper_elbow_phase",
        "cmu_v2_hand_relative_trajectory", "cmu_v2_arm_compact_sprint_posture", "cmu_v2_arm_leg_phase",
        "cmu_v2_style_similarity",
    ):
        if hasattr(env_cfg.rewards, name):
            setattr(env_cfg.rewards, name, None)

    env_cfg.rewards.leg_phase_left_shoulder_pitch = RewTerm(
        func=leg_phase_upper_joint_target_reward,
        weight=0.030,
        params={"joint_name": "left_shoulder_pitch", "table_key": "left_shoulder_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 4.00, "std": 0.28, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_right_shoulder_pitch = RewTerm(
        func=leg_phase_upper_joint_target_reward,
        weight=0.030,
        params={"joint_name": "right_shoulder_pitch", "table_key": "right_shoulder_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 4.00, "std": 0.28, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_left_elbow_pitch = RewTerm(
        func=leg_phase_upper_joint_target_reward,
        weight=0.045,
        params={"joint_name": "left_elbow_pitch", "table_key": "left_elbow_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 1.00, "std": 0.22, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_right_elbow_pitch = RewTerm(
        func=leg_phase_upper_joint_target_reward,
        weight=0.045,
        params={"joint_name": "right_elbow_pitch", "table_key": "right_elbow_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 1.00, "std": 0.22, "min_speed": 0.45, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_shoulder_lr_phase = RewTerm(
        func=leg_phase_upper_lr_phase_reward,
        weight=0.040,
        params={"left_joint_name": "left_shoulder_pitch", "right_joint_name": "right_shoulder_pitch", "left_table_key": "left_shoulder_pitch_joint", "right_table_key": "right_shoulder_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 4.00, "std": 0.85, "min_speed": 0.45, "target_scale": 0.24, "actual_scale": 0.30, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_elbow_lr_phase = RewTerm(
        func=leg_phase_upper_lr_phase_reward,
        weight=0.060,
        params={"left_joint_name": "left_elbow_pitch", "right_joint_name": "right_elbow_pitch", "left_table_key": "left_elbow_pitch_joint", "right_table_key": "right_elbow_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "amplitude_scale": 1.00, "std": 0.82, "min_speed": 0.45, "target_scale": 0.35, "actual_scale": 0.34, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_elbow_velocity_sign = RewTerm(
        func=leg_phase_upper_velocity_sign_reward,
        weight=0.060,
        params={"left_joint_name": "left_elbow_pitch", "right_joint_name": "right_elbow_pitch", "left_table_key": "left_elbow_pitch_joint", "right_table_key": "right_elbow_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "std": 0.95, "min_speed": 0.45, "target_velocity_scale": 5.5, "actual_velocity_scale": 3.2, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_shoulder_velocity_sign = RewTerm(
        func=leg_phase_upper_velocity_sign_reward,
        weight=0.025,
        params={"left_joint_name": "left_shoulder_pitch", "right_joint_name": "right_shoulder_pitch", "left_table_key": "left_shoulder_pitch_joint", "right_table_key": "right_shoulder_pitch_joint", "table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "std": 1.05, "min_speed": 0.45, "target_velocity_scale": 6.5, "actual_velocity_scale": 4.2, "asset_cfg": SceneEntityCfg("robot")},
    )
    env_cfg.rewards.leg_phase_arm_leg_antiphase = RewTerm(
        func=leg_phase_arm_leg_antiphase_reward,
        weight=0.030,
        params={"table_path": table_path, "phase_scale": phase_scale, "phase_offset": phase_offset, "min_speed": 0.45, "std": 1.0, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class G1FixedRollerLegPhaseUpperBodyFlatEnvCfg(G1FlatEnvCfg):
    """Leg-phase-conditioned CMU upper-body style without time/frame or lower-body imitation."""

    def __post_init__(self):
        super().__post_init__()
        _apply_fixed_roller_leg_phase_upper_body_tuning(self)


class G1FixedRollerLegPhaseUpperBodyFlatEnvCfg_PLAY(G1FlatEnvCfg_PLAY):
    def __post_init__(self) -> None:
        super().__post_init__()
        _apply_fixed_roller_leg_phase_upper_body_tuning(self)
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
