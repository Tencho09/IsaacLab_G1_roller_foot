#!/usr/bin/env python3
"""Run real Isaac Lab distance-target inference for fixed-roller G1 model_5499.pt.

This is intentionally small: it loads one or more RSL-RL checkpoints, fixes the
base velocity command, runs the packaged USD-based Isaac Lab task, and writes a
CSV/JSON summary. It does not train, edit USD files, or create fallback media.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
os.environ.setdefault("NVIDIA_VISIBLE_DEVICES", "all")
os.environ.setdefault("NVIDIA_DRIVER_CAPABILITIES", "all")

ISAACLAB_PATH = Path(os.environ.get("ISAACLAB_PATH", "/workspace/IsaacLab")).expanduser().resolve()
sys.path.insert(0, str(ISAACLAB_PATH / "scripts" / "reinforcement_learning" / "rsl_rl"))

from isaaclab.app import AppLauncher

import cli_args  # isort: skip


DEFAULT_TASK = "Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0"
DEFAULT_OUTPUT_DIR = str(Path.cwd() / "logs" / "reproduced_batch_100m_eval")

parser = argparse.ArgumentParser(description="Evaluate fixed-roller G1 distance-target inference.")
parser.add_argument("--task", default=DEFAULT_TASK)
parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--labels", nargs="+", required=True)
parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
parser.add_argument("--distances", nargs="+", type=float, default=[100.0])
parser.add_argument("--max_steps", nargs="+", type=int, default=[2000])
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seeds", nargs="+", type=int, default=[42])
parser.add_argument("--command_speed", type=float, default=1.4)
parser.add_argument("--contact_threshold", type=float, default=1.0)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if len(args_cli.checkpoints) != len(args_cli.labels):
    raise ValueError("--checkpoints and --labels must have the same length")
if len(args_cli.distances) != len(args_cli.max_steps):
    raise ValueError("--distances and --max_steps must have the same length")

args_cli.video = False
args_cli.enable_cameras = False
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import g1_spherical_feet  # noqa: F401
import isaaclab_tasks  # noqa: F401


def _mean(values: list[float]) -> float | None:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def _max(values: list[float]) -> float | None:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.max(clean)) if clean else None


def _min(values: list[float]) -> float | None:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    return float(np.min(clean)) if clean else None


def _quat_roll_pitch_deg(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = quat_wxyz.float()
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return torch.rad2deg(roll), torch.rad2deg(pitch)


def _force_fixed_command(base_env, vx: float) -> None:
    try:
        term = base_env.command_manager.get_term("base_velocity")
    except Exception:
        return
    command = torch.tensor([vx, 0.0, 0.0], device=base_env.device, dtype=term.vel_command_b.dtype)
    term.vel_command_b[:] = command
    if hasattr(term, "is_standing_env"):
        term.is_standing_env[:] = False
    if hasattr(term, "is_heading_env"):
        term.is_heading_env[:] = False
    if hasattr(term, "time_left"):
        term.time_left[:] = 1.0e6


def _contact_sensor(base_env):
    try:
        return base_env.scene.sensors.get("contact_forces")
    except Exception:
        return None


def _foot_contact_mask(sensor, threshold: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    if sensor is None:
        zeros = torch.zeros(1, dtype=torch.bool, device=device)
        return zeros, zeros
    force_norm = torch.linalg.norm(sensor.data.net_forces_w.detach(), dim=-1)
    foot_ids = [
        i for i, name in enumerate(sensor.body_names)
        if any(token in name.lower() for token in ("ankle_roll_link", "foot", "roller"))
    ]
    non_foot_ids = [i for i in range(len(sensor.body_names)) if i not in foot_ids]
    foot = force_norm[:, foot_ids].max(dim=1).values > threshold if foot_ids else torch.zeros(force_norm.shape[0], dtype=torch.bool, device=device)
    non_foot = force_norm[:, non_foot_ids].max(dim=1).values > threshold if non_foot_ids else torch.zeros(force_norm.shape[0], dtype=torch.bool, device=device)
    return foot, non_foot


def _make_runner(env, agent_cfg: RslRlBaseRunnerCfg, checkpoint: Path):
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(str(checkpoint))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_module = getattr(runner.alg, "policy", getattr(runner.alg, "actor_critic", None))
    return policy, policy_module


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.episode_length_s = max(max(args_cli.max_steps) * 0.02 + 1.0, float(getattr(env_cfg, "episode_length_s", 0.0)))

    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.command_speed, args_cli.command_speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    rows: list[dict[str, object]] = []
    try:
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        sensor = _contact_sensor(base_env)
        for label, checkpoint_text in zip(args_cli.labels, args_cli.checkpoints):
            checkpoint = Path(retrieve_file_path(checkpoint_text)).resolve()
            print(f"[INFO] loading checkpoint: {checkpoint}", flush=True)
            policy, policy_module = _make_runner(env, agent_cfg, checkpoint)
            for seed in args_cli.seeds:
                if hasattr(base_env, "seed"):
                    base_env.seed(int(seed))
                for distance, max_steps in zip(args_cli.distances, args_cli.max_steps):
                    env.reset()
                    _force_fixed_command(base_env, args_cli.command_speed)
                    obs = env.get_observations()

                    num_envs = base_env.num_envs
                    active = torch.ones(num_envs, dtype=torch.bool, device=base_env.device)
                    success = torch.zeros(num_envs, dtype=torch.bool, device=base_env.device)
                    steps_to_target = torch.full((num_envs,), -1, dtype=torch.int32, device=base_env.device)
                    time_to_target = torch.full((num_envs,), float("nan"), device=base_env.device)
                    initial_root = robot.data.root_pos_w.detach().clone()
                    max_displacement = torch.zeros(num_envs, device=base_env.device)
                    max_lateral = torch.zeros(num_envs, device=base_env.device)
                    done_count = 0
                    first_done_step = None
                    term_counts = {name: 0.0 for name in base_env.termination_manager.active_terms}
                    forward_velocities: list[float] = []
                    heights: list[float] = []
                    abs_rolls: list[float] = []
                    abs_pitches: list[float] = []
                    foot_contacts: list[float] = []
                    non_foot_contacts: list[float] = []
                    no_contact_streak = torch.zeros(num_envs, device=base_env.device)
                    max_no_contact_streak = torch.zeros(num_envs, device=base_env.device)

                    for step in range(int(max_steps)):
                        _force_fixed_command(base_env, args_cli.command_speed)
                        root = robot.data.root_pos_w.detach()
                        displacement = root[:, 0] - initial_root[:, 0]
                        lateral = root[:, 1] - initial_root[:, 1]
                        max_displacement = torch.maximum(max_displacement, displacement)
                        max_lateral = torch.maximum(max_lateral, torch.abs(lateral))

                        reached = active & (displacement >= float(distance))
                        success |= reached
                        steps_to_target = torch.where(reached, torch.full_like(steps_to_target, step), steps_to_target)
                        time_to_target = torch.where(reached, torch.full_like(time_to_target, step * base_env.step_dt), time_to_target)
                        active = active & ~reached
                        if not bool(active.any()):
                            break

                        roll_deg, pitch_deg = _quat_roll_pitch_deg(robot.data.root_quat_w.detach())
                        foot_contact, non_foot_contact = _foot_contact_mask(sensor, args_cli.contact_threshold, base_env.device)
                        forward_velocities.extend(float(v) for v in robot.data.root_lin_vel_w[:, 0].detach().cpu())
                        heights.extend(float(v) for v in root[:, 2].detach().cpu())
                        abs_rolls.extend(float(v) for v in torch.abs(roll_deg).detach().cpu())
                        abs_pitches.extend(float(v) for v in torch.abs(pitch_deg).detach().cpu())
                        foot_contacts.extend(float(v) for v in foot_contact.float().detach().cpu())
                        non_foot_contacts.extend(float(v) for v in non_foot_contact.float().detach().cpu())
                        no_contact_streak = torch.where(active & ~foot_contact, no_contact_streak + 1.0, torch.zeros_like(no_contact_streak))
                        max_no_contact_streak = torch.maximum(max_no_contact_streak, no_contact_streak)

                        with torch.inference_mode():
                            actions = policy(obs)
                            obs, _, dones, _ = env.step(actions)
                        if policy_module is not None and hasattr(policy_module, "reset"):
                            policy_module.reset(dones)
                        done_mask = dones.bool() if torch.is_tensor(dones) else torch.tensor(dones, device=base_env.device, dtype=torch.bool)
                        if done_mask.ndim > 1:
                            done_mask = done_mask.reshape(done_mask.shape[0], -1).any(dim=1)
                        done_now = active & done_mask
                        if bool(done_now.any()) and first_done_step is None:
                            first_done_step = step
                        done_count += int(done_now.sum().item())
                        if bool(done_now.any()):
                            for name in base_env.termination_manager.active_terms:
                                try:
                                    term_counts[name] += float(base_env.termination_manager.get_term(name).detach().float()[done_now].sum().item())
                                except Exception:
                                    pass
                        active = active & ~done_now
                        if not bool(active.any()):
                            break

                    success_count = int(success.sum().item())
                    successful_steps = steps_to_target[success]
                    successful_times = time_to_target[success]
                    path_straightness = max_displacement / torch.clamp(torch.sqrt(max_displacement**2 + max_lateral**2), min=1.0e-8)
                    row = {
                        "label": label,
                        "checkpoint": str(checkpoint),
                        "target_distance": float(distance),
                        "command_speed": float(args_cli.command_speed),
                        "seed": int(seed),
                        "num_envs": int(num_envs),
                        "max_steps": int(max_steps),
                        "success_count": success_count,
                        "success_rate": success_count / float(num_envs),
                        "time_to_target_mean": float(successful_times.float().mean().item()) if success_count else None,
                        "time_to_target_min": float(successful_times.float().min().item()) if success_count else None,
                        "steps_to_target_mean": float(successful_steps.float().mean().item()) if success_count else None,
                        "steps_to_target_min": int(successful_steps.min().item()) if success_count else None,
                        "max_forward_displacement": float(max_displacement.max().item()),
                        "average_velocity": _mean(forward_velocities),
                        "max_velocity": _max(forward_velocities),
                        "path_straightness": float(path_straightness.mean().item()),
                        "lateral_drift_max": float(max_lateral.max().item()),
                        "foot_contact_ratio": _mean(foot_contacts),
                        "no_foot_airtime": _max([float(v) for v in max_no_contact_streak.detach().cpu()]),
                        "non_foot_contacts": _mean(non_foot_contacts),
                        "min_base_height": _min(heights),
                        "max_roll": _max(abs_rolls),
                        "max_pitch": _max(abs_pitches),
                        "first_done_step": first_done_step,
                        "done_count": done_count,
                        "base_contact": term_counts.get("base_contact", 0.0),
                    }
                    for name, count in term_counts.items():
                        row[f"termination_{name}"] = count
                    rows.append(row)
                    print(json.dumps(row, indent=2, sort_keys=True), flush=True)
    finally:
        out_dir = Path(args_cli.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        if rows:
            csv_path = out_dir / "distance_target_eval_summary.csv"
            json_path = out_dir / "distance_target_eval_summary.json"
            keys = list(dict.fromkeys(key for row in rows for key in row.keys()))
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
            json_path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
            print(f"[INFO] wrote {csv_path}")
            print(f"[INFO] wrote {json_path}")
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    main()
