#!/usr/bin/env python3
"""Record real Isaac Lab inference video for fixed-roller G1 model_5499.pt.

This script records from the packaged USD-based Isaac Lab task only. It does not
train, edit the packaged USD asset, or generate fallback video/images.
"""

from __future__ import annotations

import argparse
import os
import shutil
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


parser = argparse.ArgumentParser(description="Record fixed-roller G1 inference video.")
parser.add_argument("--task", default="Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output_video", required=True)
parser.add_argument("--log_file", default=None)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--video_length", type=int, default=900)
parser.add_argument("--video_fps", type=int, default=30)
parser.add_argument("--command_speed", type=float, default=1.0)
parser.add_argument("--follow_camera", choices=["fixed", "side", "rear", "front_oblique"], default="side")
parser.add_argument("--camera_update_interval", type=int, default=1)
parser.add_argument("--show_goal_line", action="store_true")
parser.add_argument("--goal_x", type=float, default=100.0)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

args_cli.video = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import g1_spherical_feet  # noqa: F401
import isaaclab_tasks  # noqa: F401


FOLLOW_CAMERA_PRESETS = {
    "rear": {"eye_offset": (-2.35, -1.25, 1.02), "target_offset": (0.35, 0.0, 0.16)},
    "side": {"eye_offset": (0.0, -2.85, 0.96), "target_offset": (0.25, 0.0, 0.14)},
    "front_oblique": {"eye_offset": (1.85, -1.75, 1.00), "target_offset": (0.12, 0.0, 0.16)},
}


def _write(handle, message: str) -> None:
    print(message, flush=True)
    if handle is not None:
        handle.write(message + "\n")
        handle.flush()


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


def _update_follow_camera(env, root_pos_w: torch.Tensor, mode: str):
    if mode == "fixed":
        return None
    base = root_pos_w[0].detach().float().cpu()
    preset = FOLLOW_CAMERA_PRESETS[mode]
    eye = [float(base[i] + preset["eye_offset"][i]) for i in range(3)]
    target = [float(base[i] + preset["target_offset"][i]) for i in range(3)]
    env.unwrapped.sim.set_camera_view(eye=eye, target=target)
    return eye, target


def _add_goal_line(env, goal_x: float) -> None:
    stage = getattr(env.unwrapped.sim, "stage", None)
    if stage is None:
        return
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    path = "/World/RuntimeMarkers/GoalLine100m"
    cube = UsdGeom.Cube.Define(stage, path)
    cube.AddTranslateOp().Set(Gf.Vec3d(float(goal_x), 0.0, 0.035))
    cube.AddScaleOp().Set(Gf.Vec3f(0.06, 8.0, 0.035))
    mat = UsdShade.Material.Define(stage, path + "_Mat")
    shader = UsdShade.Shader.Define(stage, path + "_Mat/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0, 0.0, 0.0))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)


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
    env_cfg.episode_length_s = max(args_cli.video_length * 0.02 + 1.0, float(getattr(env_cfg, "episode_length_s", 0.0)))

    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.command_speed, args_cli.command_speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    checkpoint = Path(retrieve_file_path(args_cli.checkpoint)).resolve()
    output_video = Path(args_cli.output_video).resolve()
    output_video.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_video.parent / f".{output_video.stem}_recording"
    work_dir.mkdir(parents=True, exist_ok=True)

    log_handle = None
    if args_cli.log_file:
        log_path = Path(args_cli.log_file).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("w", encoding="utf-8")

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    if args_cli.show_goal_line:
        _add_goal_line(env, args_cli.goal_x)
    env.metadata["render_fps"] = args_cli.video_fps
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = gym.wrappers.RecordVideo(
        env,
        video_folder=str(work_dir),
        step_trigger=lambda step: step == 0,
        video_length=args_cli.video_length,
        disable_logger=True,
        name_prefix=output_video.stem,
    )
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    try:
        _write(log_handle, "# fixed-roller G1 inference recording")
        _write(log_handle, f"task: {args_cli.task}")
        _write(log_handle, f"checkpoint: {checkpoint}")
        _write(log_handle, f"output_video: {output_video}")
        _write(log_handle, f"command_speed: {args_cli.command_speed}")
        _write(log_handle, f"follow_camera: {args_cli.follow_camera}")
        _write(log_handle, f"video_length: {args_cli.video_length}")

        policy, policy_module = _make_runner(env, agent_cfg, checkpoint)
        env.reset()
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        _force_fixed_command(base_env, args_cli.command_speed)
        obs = env.get_observations()
        initial_x = robot.data.root_pos_w[:, 0].detach().clone()
        max_displacement = 0.0
        first_done_step = None

        for step in range(args_cli.video_length):
            _force_fixed_command(base_env, args_cli.command_speed)
            if step % max(args_cli.camera_update_interval, 1) == 0:
                _update_follow_camera(env, robot.data.root_pos_w, args_cli.follow_camera)
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
            if policy_module is not None and hasattr(policy_module, "reset"):
                policy_module.reset(dones)
            displacement = robot.data.root_pos_w[:, 0] - initial_x
            max_displacement = max(max_displacement, float(displacement.max().item()))
            done_mask = dones.bool() if torch.is_tensor(dones) else torch.tensor(dones, device=base_env.device, dtype=torch.bool)
            if done_mask.ndim > 1:
                done_mask = done_mask.reshape(done_mask.shape[0], -1).any(dim=1)
            if first_done_step is None and bool(done_mask.any()):
                first_done_step = step
            if step in (0, 120, 300, 600, args_cli.video_length - 1):
                _write(log_handle, f"step={step} max_forward_displacement={max_displacement:.3f}")

        _write(log_handle, f"max_forward_displacement: {max_displacement:.6f}")
        _write(log_handle, f"first_done_step: {first_done_step}")
    finally:
        env.close()
        if log_handle is not None:
            log_handle.close()
        mp4s = sorted(work_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not mp4s:
            simulation_app.close()
            raise RuntimeError(f"No mp4 produced in {work_dir}")
        shutil.copy2(mp4s[-1], output_video)
        print(f"[INFO] wrote {output_video} ({output_video.stat().st_size} bytes)", flush=True)
        simulation_app.close()


if __name__ == "__main__":
    main()
