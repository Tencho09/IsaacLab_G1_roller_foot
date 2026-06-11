"""Unitree G1 configs using the local fixed-roller-feet USD variant."""

import math
from pathlib import Path

from isaaclab_assets import G1_MINIMAL_CFG

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_G1_FIXED_ROLLER_USD = _PROJECT_ROOT / "assets" / "G1_spherical_feet" / "G1_spherical_feet.usd"

G1_FIXED_ROLLER_CFG = G1_MINIMAL_CFG.copy()
G1_FIXED_ROLLER_CFG.spawn.usd_path = str(_G1_FIXED_ROLLER_USD)

# Standing-stability tuning for the fixed rubber roller feet.
# The narrow cylindrical contact patch tips forward with the stock upright root pose.
G1_FIXED_ROLLER_CFG.init_state.pos = (0.0, 0.0, 0.77)
G1_FIXED_ROLLER_CFG.init_state.rot = (0.9996686516632753, 0.0, -0.025740763037040374, 0.0)  # -2.95 deg pitch
G1_FIXED_ROLLER_CFG.spawn.articulation_props.solver_position_iteration_count = 12
G1_FIXED_ROLLER_CFG.spawn.articulation_props.solver_velocity_iteration_count = 4
G1_FIXED_ROLLER_CFG.spawn.rigid_props.max_depenetration_velocity = 0.5
G1_FIXED_ROLLER_CFG.actuators["feet"].stiffness = {
    ".*_ankle_pitch_joint": 24.0,
    ".*_ankle_roll_joint": 20.0,
}
G1_FIXED_ROLLER_CFG.actuators["feet"].damping = {
    ".*_ankle_pitch_joint": 8.0,
    ".*_ankle_roll_joint": 6.0,
}
G1_FIXED_ROLLER_CFG.actuators["legs"].damping = {
    ".*_hip_yaw_joint": 5.0,
    ".*_hip_roll_joint": 5.0,
    ".*_hip_pitch_joint": 5.0,
    ".*_knee_joint": 10.0,
    "torso_joint": 5.0,
}


G1_FIXED_ROLLER_ACTUATOR_CFG = G1_FIXED_ROLLER_CFG.copy()
G1_FIXED_ROLLER_ACTUATOR_CFG.actuators["feet"].effort_limit_sim = 40
G1_FIXED_ROLLER_ACTUATOR_CFG.actuators["feet"].stiffness = {
    ".*_ankle_pitch_joint": 36.0,
    ".*_ankle_roll_joint": 30.0,
}
G1_FIXED_ROLLER_ACTUATOR_CFG.actuators["feet"].damping = {
    ".*_ankle_pitch_joint": 11.0,
    ".*_ankle_roll_joint": 9.0,
}
G1_FIXED_ROLLER_ACTUATOR_CFG.actuators["legs"].damping = {
    ".*_hip_yaw_joint": 5.0,
    ".*_hip_roll_joint": 5.0,
    ".*_hip_pitch_joint": 6.0,
    ".*_knee_joint": 11.0,
    "torso_joint": 5.0,
}


def _pitch_quat_wxyz(pitch_deg: float) -> tuple[float, float, float, float]:
    """Return a wxyz quaternion for root pitch; positive is nose-down forward lean."""
    half = math.radians(pitch_deg) * 0.5
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _make_forward_lean_pose_bias_cfg(
    *,
    root_pitch_deg: float,
    base_z: float,
    hip_pitch: float,
    knee: float,
    ankle_pitch: float,
):
    cfg = G1_FIXED_ROLLER_ACTUATOR_CFG.copy()
    cfg.init_state.pos = (0.0, 0.0, base_z)
    cfg.init_state.rot = _pitch_quat_wxyz(root_pitch_deg)
    cfg.init_state.joint_pos.update(
        {
            ".*_hip_pitch_joint": hip_pitch,
            ".*_knee_joint": knee,
            ".*_ankle_pitch_joint": ankle_pitch,
        }
    )
    return cfg



G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_A_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=2.0,
    base_z=0.79,
    hip_pitch=-0.08,
    knee=0.16,
    ankle_pitch=-0.08,
)
"""WeakForwardLeanPoseBias A: +2 deg root pitch with a very mild leg posture bias."""


G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_B_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=3.0,
    base_z=0.80,
    hip_pitch=-0.12,
    knee=0.22,
    ankle_pitch=-0.12,
)
"""WeakForwardLeanPoseBias B: +3 deg root pitch with a mild leg posture bias."""


G1_FIXED_ROLLER_WEAK_FORWARD_LEAN_POSE_BIAS_C_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=4.0,
    base_z=0.81,
    hip_pitch=-0.16,
    knee=0.28,
    ankle_pitch=-0.16,
)
"""WeakForwardLeanPoseBias C: +4 deg root pitch with a mild-plus leg posture bias."""

G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_A_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=5.0,
    base_z=0.79,
    hip_pitch=-0.28,
    knee=0.48,
    ankle_pitch=-0.28,
)
"""ForwardLeanPoseBias A: +5 deg root pitch with a mild symmetric leg posture bias."""


G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_B_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=8.0,
    base_z=0.80,
    hip_pitch=-0.30,
    knee=0.50,
    ankle_pitch=-0.30,
)
"""ForwardLeanPoseBias B: +8 deg root pitch, the primary candidate."""


G1_FIXED_ROLLER_FORWARD_LEAN_POSE_BIAS_C_CFG = _make_forward_lean_pose_bias_cfg(
    root_pitch_deg=10.0,
    base_z=0.81,
    hip_pitch=-0.32,
    knee=0.52,
    ankle_pitch=-0.32,
)
"""ForwardLeanPoseBias C: +10 deg root pitch, intentionally stronger for guard checking."""

"""Unitree G1 minimal-collision config with local fixed rubber roller foot geometry."""

# Backward-compatible name used by the existing local task registration.
G1_SPHERICAL_FEET_CFG = G1_FIXED_ROLLER_CFG.copy()
"""Compatibility alias; the asset now contains fixed rubber roller feet, not spherical feet."""
