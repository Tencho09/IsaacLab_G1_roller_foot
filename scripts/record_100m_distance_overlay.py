#!/usr/bin/env python3
"""Record real Isaac Lab inference video and burn in a sim-time distance overlay."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("OMNI_KIT_ALLOW_ROOT", "1")
os.environ.setdefault("NVIDIA_VISIBLE_DEVICES", "all")
os.environ.setdefault("NVIDIA_DRIVER_CAPABILITIES", "all")

ISAACLAB_PATH = Path(os.environ.get("ISAACLAB_PATH", "/workspace/IsaacLab")).expanduser().resolve()
sys.path.insert(0, str(ISAACLAB_PATH / "scripts" / "reinforcement_learning" / "rsl_rl"))

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Record G1 100m inference video with distance overlay.")
parser.add_argument("--task", required=True)
parser.add_argument("--policy_checkpoint", required=True)
parser.add_argument("--output_video", required=True)
parser.add_argument("--log_file", required=True)
parser.add_argument("--distance_csv", required=True)
parser.add_argument("--summary_json", default=None)
parser.add_argument("--all_env_trace_csv", default=None)
parser.add_argument("--source_root", default=None)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_steps", type=int, default=2000)
parser.add_argument("--video_length", type=int, default=None)
parser.add_argument("--video_fps", type=float, default=0.0)
parser.add_argument("--command_speed", type=float, default=1.4)
parser.add_argument("--follow_camera", choices=["fixed", "side", "rear", "front_oblique"], default="side")
parser.add_argument("--camera_update_interval", type=int, default=1)
parser.add_argument("--show_goal_line", action="store_true")
parser.add_argument("--goal_x", type=float, default=100.0)
parser.add_argument("--label", default="G1")
parser.add_argument("--select_best_env", action="store_true")
parser.add_argument("--dry_run_only", action="store_true")
parser.add_argument("--selected_env_id", type=int, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

if args_cli.source_root:
    source_path = Path(args_cli.source_root).expanduser().resolve()
    if str(source_path) not in sys.path:
        sys.path.insert(0, str(source_path))

args_cli.video = True
args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import cv2
import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils.hydra import hydra_task_config

import g1_spherical_feet  # noqa: F401,E402
import isaaclab_tasks  # noqa: F401,E402

FOLLOW_CAMERA_PRESETS = {
    "rear": {"eye_offset": (-2.35, -1.25, 1.02), "target_offset": (0.35, 0.0, 0.16)},
    "side": {"eye_offset": (0.0, -2.85, 0.96), "target_offset": (0.25, 0.0, 0.14)},
    "front_oblique": {"eye_offset": (1.85, -1.75, 1.00), "target_offset": (0.12, 0.0, 0.16)},
}


def _write(handle, message: str) -> None:
    print(message, flush=True)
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


def _update_follow_camera(env, root_pos_w: torch.Tensor, mode: str, env_id: int) -> None:
    if mode == "fixed":
        return
    env_id = max(0, min(int(env_id), root_pos_w.shape[0] - 1))
    base = root_pos_w[env_id].detach().float().cpu()
    preset = FOLLOW_CAMERA_PRESETS[mode]
    eye = [float(base[i] + preset["eye_offset"][i]) for i in range(3)]
    target = [float(base[i] + preset["target_offset"][i]) for i in range(3)]
    env.unwrapped.sim.set_camera_view(eye=eye, target=target)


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


def _make_env(task: str, env_cfg, agent_cfg, render: bool):
    env = gym.make(task, cfg=env_cfg, render_mode="rgb_array" if render else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    return RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)


def _burn_distance_overlay(src_video: Path, dst_video: Path, rows: list[dict[str, Any]], label: str, fps: float, env_id: int) -> int:
    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open recorded video: {src_video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(fps) if float(fps) > 0.0 else (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    tmp_mp4v = dst_video.with_suffix(".mp4v.tmp.mp4")
    h264_tmp = dst_video.with_suffix(".h264.tmp.mp4")
    writer = cv2.VideoWriter(str(tmp_mp4v), cv2.VideoWriter_fourcc(*"mp4v"), source_fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open overlay video writer: {tmp_mp4v}")
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        row = rows[min(frame_idx, len(rows) - 1)] if rows else {"distance_m": 0.0, "sim_time_s": 0.0, "reached": False}
        distance = float(row["distance_m"])
        sim_time = float(row["sim_time_s"])
        reached = bool(row.get("reached", False))
        lines = [
            f"Distance: {distance:6.2f} m",
            f"Sim time: {sim_time:5.2f} s",
            "Target: 100 m",
            f"Env: {env_id}",
        ]
        if reached:
            lines.append("Reached 100m")
        x0 = width - 390
        y0 = 18
        cv2.rectangle(frame, (x0, y0), (width - 18, y0 + 34 * len(lines) + 18), (0, 0, 0), thickness=-1)
        for idx, text in enumerate(lines):
            color = (60, 255, 60) if text == "Reached 100m" else (255, 255, 255)
            cv2.putText(frame, text, (x0 + 16, y0 + 34 + 32 * idx), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
        cv2.putText(frame, label, (24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        frame_idx += 1
    cap.release()
    writer.release()
    if frame_idx == 0:
        raise RuntimeError(f"No frames read from recorded video: {src_video}")

    import subprocess

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_mp4v), "-an", "-c:v", "libx264",
            "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(h264_tmp),
        ],
        check=True,
    )
    shutil.move(str(h264_tmp), str(dst_video))
    tmp_mp4v.unlink(missing_ok=True)
    return frame_idx


def _disable_runtime_debug_visualizers(base_env) -> None:
    command_manager = getattr(base_env, "command_manager", None)
    if command_manager is None:
        return
    if hasattr(command_manager, "set_debug_vis"):
        try:
            command_manager.set_debug_vis(False)
        except Exception:
            pass
    try:
        term = command_manager.get_term("base_velocity")
    except Exception:
        return
    if hasattr(term, "set_debug_vis"):
        try:
            term.set_debug_vis(False)
        except Exception:
            pass
    for visualizer_name in ("goal_vel_visualizer", "current_vel_visualizer"):
        visualizer = getattr(term, visualizer_name, None)
        if visualizer is not None and hasattr(visualizer, "set_visibility"):
            visualizer.set_visibility(False)


def _rollout(env, policy, policy_module, base_env, robot, max_steps: int, command_speed: float, goal_x: float, record: bool, follow_env_id: int | None = None):
    if hasattr(base_env, "seed"):
        base_env.seed(int(args_cli.seed))
    env.reset()
    _force_fixed_command(base_env, command_speed)
    obs = env.get_observations()
    initial_x = robot.data.root_pos_w[:, 0].detach().clone()
    num_envs = int(base_env.num_envs)
    step_dt = float(base_env.step_dt)
    reached_steps = [-1 for _ in range(num_envs)]
    reached_times = [None for _ in range(num_envs)]
    max_distances = [0.0 for _ in range(num_envs)]
    selected_rows: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    prev_selected_distance = 0.0
    selected_id = int(follow_env_id or 0)

    for step in range(max_steps):
        _force_fixed_command(base_env, command_speed)
        if record and follow_env_id is not None and step % max(args_cli.camera_update_interval, 1) == 0:
            _update_follow_camera(env, robot.data.root_pos_w, args_cli.follow_camera, int(follow_env_id))
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
        if policy_module is not None and hasattr(policy_module, "reset"):
            policy_module.reset(dones)

        sim_time = (step + 1) * step_dt
        displacement = torch.clamp(robot.data.root_pos_w[:, 0] - initial_x, min=0.0)
        for env_id in range(num_envs):
            distance = min(float(displacement[env_id].item()), float(goal_x))
            max_distances[env_id] = max(max_distances[env_id], distance)
            reached = distance >= float(goal_x)
            if reached and reached_steps[env_id] < 0:
                reached_steps[env_id] = step + 1
                reached_times[env_id] = sim_time
            if args_cli.all_env_trace_csv:
                all_rows.append({"step": step + 1, "sim_time_s": sim_time, "env_id": env_id, "distance_m": distance, "reached": reached})
        if follow_env_id is not None:
            selected_distance = min(float(displacement[selected_id].item()), float(goal_x))
            selected_speed = max(0.0, (selected_distance - prev_selected_distance) / step_dt)
            prev_selected_distance = selected_distance
            selected_rows.append(
                {
                    "step": step + 1,
                    "sim_time_s": sim_time,
                    "env_id": selected_id,
                    "distance_m": selected_distance,
                    "speed_mps": selected_speed,
                    "reached": selected_distance >= float(goal_x),
                }
            )
        if all(step >= 0 for step in reached_steps):
            if record:
                pass
            else:
                break
    return {
        "step_dt": step_dt,
        "reached_steps": reached_steps,
        "reached_times": reached_times,
        "max_distances": max_distances,
        "selected_rows": selected_rows,
        "all_rows": all_rows,
    }


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    max_steps = int(args_cli.video_length or args_cli.max_steps)
    cfg_step_dt = float(getattr(env_cfg.sim, "dt", 0.005)) * float(getattr(env_cfg, "decimation", 4))
    env_cfg.episode_length_s = max(max_steps * cfg_step_dt + 1.0, float(getattr(env_cfg, "episode_length_s", 0.0)))

    if hasattr(env_cfg.commands.base_velocity, "debug_vis"):
        env_cfg.commands.base_velocity.debug_vis = False
    if hasattr(env_cfg.commands.base_velocity, "resampling_time_range"):
        env_cfg.commands.base_velocity.resampling_time_range = (1.0e6, 1.0e6)
    if hasattr(env_cfg.commands.base_velocity, "rel_standing_envs"):
        env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    if hasattr(env_cfg.commands.base_velocity, "rel_heading_envs"):
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (args_cli.command_speed, args_cli.command_speed)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)

    checkpoint = Path(retrieve_file_path(args_cli.policy_checkpoint)).resolve()
    output_video = Path(args_cli.output_video).resolve()
    log_path = Path(args_cli.log_file).resolve()
    distance_csv = Path(args_cli.distance_csv).resolve()
    summary_json = Path(args_cli.summary_json).resolve() if args_cli.summary_json else None
    all_env_trace_csv = Path(args_cli.all_env_trace_csv).resolve() if args_cli.all_env_trace_csv else None
    output_video.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    distance_csv.parent.mkdir(parents=True, exist_ok=True)
    if summary_json:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
    if all_env_trace_csv:
        all_env_trace_csv.parent.mkdir(parents=True, exist_ok=True)
    work_dir = output_video.parent / f".{output_video.stem}_recording"
    work_dir.mkdir(parents=True, exist_ok=True)
    raw_video = work_dir / f"{output_video.stem}_raw.mp4"

    with log_path.open("w", encoding="utf-8") as log_handle:
        _write(log_handle, "# G1 100m inference recording with distance overlay")
        _write(log_handle, f"task: {args_cli.task}")
        _write(log_handle, f"checkpoint: {checkpoint}")
        _write(log_handle, f"output_video: {output_video}")
        _write(log_handle, f"distance_csv: {distance_csv}")
        _write(log_handle, f"num_envs: {args_cli.num_envs}")
        _write(log_handle, f"seed: {args_cli.seed}")
        _write(log_handle, f"command_speed: {args_cli.command_speed}")
        _write(log_handle, f"max_steps: {max_steps}")

        selected_env_id = args_cli.selected_env_id
        dry_result = None
        if args_cli.select_best_env or selected_env_id is None:
            dry_env = _make_env(args_cli.task, env_cfg, agent_cfg, render=False)
            try:
                dry_base = dry_env.unwrapped
                _disable_runtime_debug_visualizers(dry_base)
                dry_robot = dry_base.scene["robot"]
                policy, policy_module = _make_runner(dry_env, agent_cfg, checkpoint)
                dry_result = _rollout(dry_env, policy, policy_module, dry_base, dry_robot, int(args_cli.max_steps), args_cli.command_speed, args_cli.goal_x, record=False)
                reached = [(i, t) for i, t in enumerate(dry_result["reached_times"]) if t is not None]
                if reached:
                    selected_env_id = min(reached, key=lambda item: float(item[1]))[0]
                else:
                    selected_env_id = max(range(len(dry_result["max_distances"])), key=lambda i: dry_result["max_distances"][i])
                _write(log_handle, f"dry_best_env_id: {selected_env_id}")
                _write(log_handle, f"dry_reached_times: {dry_result['reached_times']}")
            finally:
                dry_env.close()
            if args_cli.dry_run_only:
                dry_summary = {
                    "task": args_cli.task,
                    "checkpoint": str(checkpoint),
                    "num_envs": int(args_cli.num_envs),
                    "seed": int(args_cli.seed),
                    "command_speed": float(args_cli.command_speed),
                    "target_distance_m": float(args_cli.goal_x),
                    "env_id": int(selected_env_id),
                    "time_to_100m_s": dry_result["reached_times"][int(selected_env_id)],
                    "steps_to_100m": dry_result["reached_steps"][int(selected_env_id)],
                    "dry_run": dry_result,
                    "success": dry_result["reached_times"][int(selected_env_id)] is not None,
                    "fallback_used": False,
                }
                if summary_json:
                    summary_json.write_text(json.dumps(dry_summary, indent=2, sort_keys=True), encoding="utf-8")
                _write(log_handle, json.dumps(dry_summary, indent=2, sort_keys=True))
                simulation_app.close()
                return

        video_env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
        if args_cli.show_goal_line:
            _add_goal_line(video_env, args_cli.goal_x)
        video_step_dt = float(video_env.unwrapped.step_dt)
        render_stride = 1
        video_fps = 1.0 / (video_step_dt * render_stride)
        if float(args_cli.video_fps) > 0.0 and abs(float(args_cli.video_fps) - video_fps) > 1.0e-6:
            _write(log_handle, f"requested_video_fps: {args_cli.video_fps} ignored_for_realtime_sim_fps: {video_fps}")
        _write(log_handle, f"video_step_dt: {video_step_dt}")
        _write(log_handle, f"video_fps: {video_fps}")
        _write(log_handle, "base_velocity_debug_vis: False")
        video_env.metadata["render_fps"] = video_fps
        if isinstance(video_env.unwrapped, DirectMARLEnv):
            video_env = multi_agent_to_single_agent(video_env)
        video_env = gym.wrappers.RecordVideo(
            video_env,
            video_folder=str(work_dir),
            step_trigger=lambda step: step == 0,
            video_length=max_steps,
            disable_logger=True,
            name_prefix=f"{output_video.stem}_raw",
        )
        video_env = RslRlVecEnvWrapper(video_env, clip_actions=agent_cfg.clip_actions)

        try:
            video_base = video_env.unwrapped
            _disable_runtime_debug_visualizers(video_base)
            video_robot = video_base.scene["robot"]
            policy, policy_module = _make_runner(video_env, agent_cfg, checkpoint)
            result = _rollout(
                video_env,
                policy,
                policy_module,
                video_base,
                video_robot,
                max_steps,
                args_cli.command_speed,
                args_cli.goal_x,
                record=True,
                follow_env_id=int(selected_env_id),
            )
        finally:
            video_env.close()

        selected_rows = result["selected_rows"]
        with distance_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["step", "sim_time_s", "env_id", "distance_m", "speed_mps", "reached"])
            writer.writeheader()
            writer.writerows(selected_rows)
        if all_env_trace_csv:
            with all_env_trace_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["step", "sim_time_s", "env_id", "distance_m", "reached"])
                writer.writeheader()
                writer.writerows(result["all_rows"])

        mp4s = sorted(work_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not mp4s:
            raise RuntimeError(f"No mp4 produced in {work_dir}")
        shutil.copy2(mp4s[-1], raw_video)
        overlay_frame_count = _burn_distance_overlay(raw_video, output_video, selected_rows, args_cli.label, video_fps, int(selected_env_id))

        selected_time = result["reached_times"][int(selected_env_id)]
        selected_step = result["reached_steps"][int(selected_env_id)]
        success = selected_time is not None
        video_duration_s = overlay_frame_count / video_fps if video_fps > 0.0 else None
        final_trace_sim_time_s = float(selected_rows[-1]["sim_time_s"]) if selected_rows else None
        video_trace_time_delta_s = (
            abs(float(video_duration_s) - final_trace_sim_time_s)
            if video_duration_s is not None and final_trace_sim_time_s is not None
            else None
        )
        summary = {
            "task": args_cli.task,
            "checkpoint": str(checkpoint),
            "output_video": str(output_video),
            "distance_csv": str(distance_csv),
            "all_env_trace_csv": str(all_env_trace_csv) if all_env_trace_csv else None,
            "num_envs": int(args_cli.num_envs),
            "seed": int(args_cli.seed),
            "command_speed": float(args_cli.command_speed),
            "target_distance_m": float(args_cli.goal_x),
            "step_dt": float(result["step_dt"]),
            "video_fps": float(video_fps),
            "video_frame_count": int(overlay_frame_count),
            "video_duration_s": video_duration_s,
            "final_trace_sim_time_s": final_trace_sim_time_s,
            "video_trace_time_delta_s": video_trace_time_delta_s,
            "render_stride": int(render_stride),
            "command_debug_visualizers_disabled": True,
            "env_id": int(selected_env_id),
            "steps_to_100m": None if selected_step < 0 else int(selected_step),
            "time_to_100m_s": selected_time,
            "success": bool(success),
            "fallback_used": False,
            "dry_run": dry_result,
            "video_run_reached_times": result["reached_times"],
            "video_run_max_distances": result["max_distances"],
        }
        if summary_json:
            summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        _write(log_handle, json.dumps(summary, indent=2, sort_keys=True))
        print(f"[INFO] wrote {output_video} ({output_video.stat().st_size} bytes)", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
