#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/IsaacLab}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-all}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"

python "$PACKAGE_ROOT/scripts/evaluate_distance_target.py" \
  --task Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0 \
  --checkpoints "$PACKAGE_ROOT/models/model_5499.pt" \
  --labels baseline_distance5499 \
  --output_dir "$PACKAGE_ROOT/logs/reproduced_batch_100m_eval" \
  --distances 100 \
  --max_steps 2000 \
  --num_envs 8 \
  --seeds 42 \
  --command_speed 1.4 \
  --headless
