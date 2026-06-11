"""Minimal reward utilities used by model_5499 training (extracted).

This file contains a focused subset of reward helpers and terms that
were used by the DistanceEndurance / DynamicForwardPropulsion tuning
that produced `models/model_5499.pt`.

The implementations are reduced to the core functions needed for
local inspection of reward values in a running Isaac Lab env.
"""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg


def base_pitch_rad(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinp = 2.0 * (w * y - z * x)
    return torch.asin(torch.clamp(sinp, -1.0, 1.0))


def base_roll_rad(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    q = asset.data.root_quat_w.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    return torch.atan2(sinr_cosp, cosr_cosp)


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


def stance_foot_kinematics_from_base(
    env,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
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


def forward_progress_reward(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    dt = getattr(env, "step_dt", None)
    if dt is None:
        dt = getattr(env, "physics_dt", 1.0 / 60.0)
    return torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0) * float(dt)


def dynamic_forward_lean_exp(
    env,
    pitch_per_mps: float = math.radians(6.0),
    max_pitch: float = math.radians(10.0),
    std: float = math.radians(5.0),
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset = env.scene[asset_cfg.name]
    pitch = base_pitch_rad(env, asset_cfg)
    forward_speed = torch.clamp(asset.data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    target = torch.clamp(pitch_per_mps * torch.clamp(forward_speed, min=0.0), min=0.0, max=max_pitch)
    return gate * torch.exp(-torch.square((pitch - target) / std))


def pitch_upper_bound_l2(env, upper_pitch: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    pitch = base_pitch_rad(env, asset_cfg)
    return torch.square(torch.clamp(pitch - upper_pitch, min=0.0))


def roll_upper_bound_l2(env, upper_roll: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    roll = torch.abs(base_roll_rad(env, asset_cfg))
    return torch.square(torch.clamp(roll - upper_roll, min=0.0))


def stance_foot_offset_from_base(
    env,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
    offset, any_contact, _, _, single_left, single_right = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    return offset, any_contact, single_left, single_right


def rear_stance_band_reward(
    env,
    min_offset: float = 0.05,
    max_offset: float = 0.25,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
    offset, any_contact, _, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    forward_speed = torch.clamp(env.scene[asset_cfg.name].data.root_lin_vel_w[:, 0], min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    lower_gate = torch.clamp((offset - min_offset) / 0.05, min=0.0, max=1.0)
    upper_gate = torch.clamp((max_offset - offset) / 0.05, min=0.0, max=1.0)
    return any_contact * speed_gate * lower_gate * upper_gate


def dynamic_propulsion_reward(
    env,
    min_offset: float = 0.05,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.4,
    speed_gate_width: float = 0.35,
    relative_speed_scale: float = 1.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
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
):
    offset, any_contact, _, root_vel_x, _, _ = stance_foot_kinematics_from_base(
        env, contact_threshold, asset_cfg, contact_sensor_cfg
    )
    forward_speed = torch.clamp(root_vel_x, min=0.0)
    speed_gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return any_contact * speed_gate * torch.square(torch.clamp(margin - offset, min=0.0))


def foot_too_far_behind_com_l2(
    env,
    max_offset: float = 0.22,
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
    offset, any_contact, _, _, _, _ = stance_foot_kinematics_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    return any_contact * torch.square(torch.clamp(offset - max_offset, min=0.0))


def no_foot_contact_l1(
    env,
    contact_threshold: float = 1.0,
    speed_gate_min: float = 0.35,
    speed_gate_width: float = 0.45,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces"),
):
    _, any_contact, _, _ = stance_foot_offset_from_base(env, contact_threshold, asset_cfg, contact_sensor_cfg)
    forward_speed = torch.clamp(env.scene[asset_cfg.name].data.root_lin_vel_w[:, 0], min=0.0)
    gate = torch.clamp((forward_speed - speed_gate_min) / max(speed_gate_width, 1.0e-6), min=0.0, max=1.0)
    return gate * (1.0 - any_contact)
