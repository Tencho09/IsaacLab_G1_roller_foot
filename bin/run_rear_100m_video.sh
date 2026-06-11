#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/IsaacLab}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-all}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"

python "$PACKAGE_ROOT/scripts/record_inference_fixed_roller.py" \
  --task Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0 \
  --checkpoint "$PACKAGE_ROOT/models/model_5499.pt" \
  --output_video "$PACKAGE_ROOT/videos/reproduced_distance_target_100m_model5499_follow_rear.mp4" \
  --log_file "$PACKAGE_ROOT/logs/reproduced_distance_target_100m_model5499_follow_rear.log" \
  --num_envs 1 \
  --video_length 900 \
  --follow_camera rear \
  --video_fps 30 \
  --show_goal_line \
  --goal_x 100.0 \
  --headless
