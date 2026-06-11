#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ISAACLAB_PATH="${ISAACLAB_PATH:-/workspace/IsaacLab}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export NVIDIA_VISIBLE_DEVICES="${NVIDIA_VISIBLE_DEVICES:-all}"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"

python -m pip install -e "$PACKAGE_ROOT/source/g1_spherical_feet"

echo "Installed g1_spherical_feet extension from: $PACKAGE_ROOT/source/g1_spherical_feet"
echo "ISAACLAB_PATH=$ISAACLAB_PATH"
