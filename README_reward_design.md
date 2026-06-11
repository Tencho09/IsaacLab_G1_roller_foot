# Reward Design Notes

This document describes the reward-design intent behind the fixed roller feet G1
`model_5499.pt` policy and the standard Unitree G1 `model_1499.pt` comparison
policy. It is meant to make the comparison reproducible and understandable from
the files and logs included in this workspace. It is not a USD, URDF, or asset
editing note.

Generated/updated: 2026-06-11

## 1. Overview

- The fixed roller feet policy discussed here is `models/model_5499.pt`.
- No `model_4599.pt` or `model4599.pt` file was found in this distribution, so
  this document uses the known fastest packaged checkpoint, `model_5499.pt`.
- The standard Unitree G1 comparison policy is `model_1499.pt`. A local copy is
  included at `models/standard_g1/model_1499.pt`; it was copied from the project
  checkpoint tree:
  `/workspace/projects/g1_spherical_feet/checkpoints/g1_standard_distance_endurance/2026-06-07_03-08-18_standard_distance_endurance_from_scratch/model_1499.pt`.
- Both policies are compared through the same distance/endurance idea: reward
  useful forward progress, keep contacts clean, avoid invalid collapse, and
  evaluate by target-distance success and time.
- In the available logs, fixed roller feet are faster over 100m, while standard
  G1 `model_1499.pt` is stronger over 500m stability.
- The notes below are based on existing source config, README files, CSV/JSON
  logs, and generated summaries. No training, inference, video generation, USD
  editing, URDF generation, or fallback media generation was performed while
  writing this document.

## 2. Compared Policies

| Robot | Checkpoint | Task | Main result | Notes |
|---|---|---|---|---|
| Fixed roller feet G1 | `models/model_5499.pt` | `Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0` | 100m overlay best env: `11.10s`; batch/eval known mean: `12.19s`; 500m success: `0.625` | Uses the fixed roller foot USD/config in this package. The 100m batch eval reproduced min is `11.10s`. |
| Standard Unitree G1 | `models/standard_g1/model_1499.pt` | `Isaac-Velocity-Flat-G1-Standard-DistanceEndurance-v0` | 100m overlay best env: `15.40s`; known eval mean: `15.84s`; 500m success: `1.0` | Uses the standard G1 asset/config from the project tree. The local checkpoint copy matches the project source checkpoint and was selected as the overall stable standard-G1 policy. |

The trimmed distribution registers the fixed roller replay task directly. The
standard G1 task is still referenced from the project tree for comparison, while
`model_1499.pt` is now also included locally under `models/standard_g1/`.

## 3. Reward Design Philosophy

- The objective was not just "do not fall." The useful behavior is fast,
  distance-covering locomotion that remains valid over long rollouts.
- Evaluation focused on reaching 100m, 250m, and 500m targets, with both success
  rate and time-to-target used as decision criteria.
- Low posture was not treated as automatically bad. A fast, clean, forward-lean
  running posture was allowed when it remained controlled.
- Collapse was still guarded strongly. Base contact, non-foot contact, bad
  orientation, and low-base collapse were either termination conditions,
  penalties, or evaluation failure signals.
- Fixed roller and standard G1 were compared with the same distance/endurance
  surface where possible, so observed differences are not only reward effects;
  foot shape, contact behavior, morphology, curriculum, and evaluation settings
  all matter.

## 4. Main Reward Components

The table lists reward components that exist in the source config family or the
packaged reward extraction. Weight values are included only where they were
visible in source. For full details, inspect
`source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/flat_env_cfg.py`.

| Component | Source names | Purpose | Effect on 100m or 500m behavior |
|---|---|---|---|
| Forward velocity tracking | `track_lin_vel_xy_exp`, `forward_velocity_bonus` | Encourages matching forward command speed and maintaining positive x velocity. | Helps both policies cover distance instead of only surviving. Fixed DistanceEndurance uses visible weights `3.55` and `2.0`. |
| Forward progress | `forward_progress_reward`, `forward_progress` | Rewards positive world-x root velocity scaled by env step time. | Directly biases toward accumulating distance. Fixed DistanceEndurance weight is `20.0`. |
| Distance target evaluation | target distances in eval scripts and logs | 100m/250m/500m are evaluation targets, not an explicit reward term found in the packaged DistanceEndurance config. | Used to choose checkpoints and compare best, mean, and success-rate behavior. |
| Dynamic forward lean | `dynamic_forward_lean`, `dynamic_forward_lean_exp`, `pitch_upper_bound`, `pitch_backward_bound`, `roll_upper_bound` | Allows a speed-dependent forward lean while bounding excessive pitch/roll. | Supports fast low forward running without making static crouch the objective. Fixed DistanceEndurance weight for `dynamic_forward_lean` is `0.35`. |
| Rear stance and propulsion | `rear_stance_reward`, `propulsion_reward`, `dynamic_propulsion_reward` | Rewards useful rear-foot stance and push-off behind the base/COM proxy. | Important for the fixed roller gait, where rolling contact can turn rear stance into speed. Fixed DistanceEndurance weights are `2.1` and `1.8`. |
| Braking and bad stance guards | `braking_penalty`, `braking_foot_ahead_penalty_l2`, `foot_too_far_behind_com_penalty` | Penalizes stance/contact positions that brake forward motion or create unstable over-extension. | Helps avoid fast-looking but inefficient or collapsing steps. Fixed DistanceEndurance `braking_penalty` weight is `-46.0`. |
| Foot contact continuity | `no_foot_contact_penalty`, `feet_slide`, `feet_air_time` | Encourages usable contact while discouraging uncontrolled sliding or airborne-only behavior. | Helps distinguish real simulation locomotion from hopping/falling artifacts. Fixed DistanceEndurance uses `no_foot_contact_penalty=-0.08` and `feet_slide=-0.22`. |
| Height survival and collapse guards | `height_survival_0p62`, `height_below_0p60`, `height_below_0p58`, `height_below_0p55`, `height_below_0p52`, `height_below_0p50` | Penalizes progressively unsafe low base heights while still allowing valid low forward lean. | Prevents speed exploits that sink into collapse. Fixed DistanceEndurance includes visible weights from `0.75` down to `-1000.0`; standard G1 adjusts this surface for its morphology. |
| Orientation stability | `flat_orientation_l2`, `pitch_drift_l2`, `pitch_upper_bound`, `roll_upper_bound`, `bad_base_orientation` | Keeps pitch/roll inside a valid running envelope. | Stops "fast but broken" policies that win distance briefly by tumbling. |
| Straightness and yaw discipline | `lateral_velocity_l2`, `lateral_drift_l2`, `yaw_rate_l2`, `yaw_drift_l2`, `path_straightness_reward` | Penalizes drift/yaw or rewards straight-lane progress in later variants. | The comparison logs report path straightness; standard `model_1499.pt` remains strong at 100/250/500m. Some explicit straightness terms are present in the source config family, especially speed/straight variants. |
| Non-foot and base contact safety | `undesired_contacts`, `base_contact`, evaluation `non_foot_contacts` | Keeps legal contact on foot/ankle bodies and rejects torso/head/arm/knee contact. | Both compared 100m summaries report `base_contact=0.0` and `non_foot_contacts=0.0` where available. |
| Action and energy regularization | `action_rate_l2`, `dof_torques_l2`, `joint_vel_l2` | Reduces thrashing, torque spikes, and control noise. | Improves robustness over longer rollouts and discourages unstable high-frequency motion. |
| Joint posture regularization | `joint_deviation_hip`, `joint_deviation_knee`, `joint_deviation_ankle`, `joint_deviation_arms`, `joint_deviation_torso`, `dof_pos_limits` | Keeps the policy inside plausible joint ranges. | Helps prevent invalid posture solutions while allowing the learned gait to exploit morphology. |

### Visible DistanceEndurance values

For fixed roller DistanceEndurance, the source config visibly sets these core
values:

| Term | Fixed roller DistanceEndurance value |
|---|---:|
| `track_lin_vel_xy_exp.weight` | `3.55` |
| `forward_velocity_bonus.weight` | `2.0` |
| `forward_progress.weight` | `20.0` |
| `dynamic_forward_lean.weight` | `0.35` |
| `pitch_upper_bound.weight` | `-38.0` |
| `roll_upper_bound.weight` | `-26.0` |
| `braking_penalty.weight` | `-46.0` |
| `rear_stance_reward.weight` | `2.1` |
| `propulsion_reward.weight` | `1.8` |
| `no_foot_contact_penalty.weight` | `-0.08` |
| `feet_slide.weight` | `-0.22` |
| `action_rate_l2.weight` | `-0.007` |
| `dof_torques_l2.weight` | `-3.0e-6` |
| `height_survival_0p62.weight` | `0.75` |
| `height_below_0p60.weight` | `-220.0` |
| `height_below_0p58.weight` | `-360.0` |
| `height_below_0p55.weight` | `-760.0` |
| `height_below_0p52.weight` | `-820.0` |
| `height_below_0p50.weight` | `-1000.0` |

The standard G1 project config starts from the same fixed roller
DistanceEndurance surface, replaces the robot asset with `G1_STANDARD_CFG`,
changes foot contact body patterns to `.*_ankle_roll_link`, keeps the same
command curriculum, and adjusts the height/collapse guard for standard G1:
`height_survival_0p62=0.70`, `height_below_0p60=-120.0`,
`height_below_0p58=-190.0`, `height_below_0p55=-620.0`,
`height_below_0p52=-820.0`, `height_below_0p50=-1000.0`.

## 5. Termination and Safety Guards

Safety guards were necessary because a fast simulation trace is not useful if it
comes from an invalid body contact or collapse.

- `base_contact`: illegal contact on pelvis, torso, head, shoulder, elbow, palm,
  or knee bodies. The fixed roller config sets the contact threshold to `1.0`.
- `low_base_height`: terminates when the root/base is below a configured minimum.
  For DistanceEndurance, fixed roller sets this to `0.48`; standard G1 project
  tuning sets it to `0.42`.
- `bad_base_orientation`: terminates excessive pitch/roll. Both fixed
  DistanceEndurance and the standard project tuning use a `72 deg` limit in the
  inspected configs.
- `undesired_contacts` and evaluation `non_foot_contacts`: penalize or measure
  non-foot contacts even when they do not immediately explain target time.
- NaN or simulation failure is not a named reward term in the inspected
  DistanceEndurance config. Operationally, an invalid rollout should be treated
  as failed evaluation rather than a successful fast run.
- Extreme collapse is handled through the low-base, orientation, height-below,
  base-contact, and non-foot-contact checks above.

## 6. Fixed Roller Feet G1: Reward Interpretation

Fixed roller `model_5499.pt` is the fast 100m policy in this package.

- Actual packaged checkpoint: `models/model_5499.pt`.
- Task: `Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0`.
- Corrected 100m overlay best env: `11.10s`, env `1`, `555` steps.
- Known comparison mean for 100m: `12.19s`.
- Known 500m success rate: `0.625`.
- The comparison log classifies the fixed roller policy as
  `good_low_forward_lean_form`.

The reward design pushes forward speed and progress, while rear-stance and
propulsion terms make sense for the roller foot contact pattern. The roller foot
geometry likely contributes strongly: the reward can encourage the gait, but the
physical contact model determines how easily that gait becomes fast.

The 500m result is weaker than standard G1 `model_1499.pt`, which suggests that
100m sprint speed and long-distance directional stability are not the same
objective for this morphology.

## 7. Standard G1: Reward Interpretation

Standard G1 `model_1499.pt` uses the same distance/endurance idea, but with the
standard Unitree G1 asset and foot contact naming.

- Task: `Isaac-Velocity-Flat-G1-Standard-DistanceEndurance-v0`.
- Checkpoint: local copy `models/standard_g1/model_1499.pt`; source checkpoint
  `/workspace/projects/g1_spherical_feet/checkpoints/g1_standard_distance_endurance/2026-06-07_03-08-18_standard_distance_endurance_from_scratch/model_1499.pt`.
- Corrected 100m overlay best env: `15.40s`, env `6`, `770` steps.
- Known 100m eval mean: `15.84s`.
- Known success rates: `100m=1.0`, `250m=1.0`, `500m=1.0`.
- The 500m comparison log reports mean `72.64s`, min `68.22s`,
  path straightness `0.923`, `base_contact=0.0`, and `non_foot_contacts=0.0`.

This policy is slower than fixed roller over 100m, but it is the stronger
overall standard-G1 checkpoint because it stays valid over 500m.

## 8. Why model_1499 Was Chosen Over Faster Standard Checkpoints

The project comparison logs show a clear speed/stability tradeoff among standard
G1 checkpoints.

| Standard checkpoint | 100m result | 250m result | 500m result | Interpretation |
|---|---|---|---|---|
| `model_1499.pt` | mean `15.84s`, min `15.40s`, success `1.0` | mean `36.90s`, min `35.04s`, success `1.0` | mean `72.64s`, min `68.22s`, success `1.0` | Overall best. Clean contact and stable long-distance behavior. |
| `model_1750.pt` | mean `13.97s`, min `13.44s`, success `1.0` | mean `32.73s`, min `30.36s`, success `1.0` | success `0.375` | Faster at 100/250m but 500m stability collapses. |
| `model_2000.pt` | mean `12.97s`, min `12.20s`, success `1.0` | success `0.75` | success `0.0` | Fastest evaluated standard 100m checkpoint, but unusable as overall long-distance policy. |
| `model_2250.pt` | mean `13.00s`, min `12.28s`, success `1.0` | mean `31.47s`, min `28.28s`, success `1.0` | success `0.625` | Partial recovery, but lower contact ratio and weaker 500m straightness/stability. |

For standard G1, `model_1499.pt` was chosen because it succeeds at all three
target distances and remains contact-clean. Faster probes showed that pushing
speed alone could damage 500m stability.

## 9. Evaluation Consistency

The corrected overlay videos were regenerated so video duration and overlay
simulation time match.

- `env.step_dt = 0.02s`.
- Because one simulation step is recorded as one frame, the MP4 writer uses
  `video_fps = 1.0 / env.step_dt = 50.0fps`.
- Overlay `Sim time` is read from the recorded simulation trace, not from
  wall-clock time.
- The corrected videos use batch-like evaluation conditions:
  `num_envs=8`, `seed=42`, `command_speed=1.4`, x-axis root displacement, and
  RSL-RL checkpoint loading through the same runner path.
- The recorder selects or follows the best reaching environment, matching the
  way batch eval reports a best/min environment.
- The videos are real Isaac Lab simulation recordings. `fallback_used=false` in
  the summaries.

Corrected overlay outputs:

| Robot | Video | Env | 100m time | Steps | Video fps | Duration check |
|---|---|---:|---:|---:|---:|---|
| Fixed roller G1 | `videos/comparison_100m/fixed_roller_model_5499_100m_overlay_best_env.mp4` | `1` | `11.10s` | `555` | `50.0` | MP4 `17.98s`, final trace `18.00s`, delta `0.02s` |
| Standard G1 | `videos/comparison_100m/standard_g1_model_1499_100m_overlay_best_env.mp4` | `6` | `15.40s` | `770` | `50.0` | MP4 `17.98s`, final trace `18.00s`, delta `0.02s` |

## 10. Limitations

- This package is trimmed for replay and comparison. Some complete training
  history and standard-G1 artifacts live under `/workspace/projects/g1_spherical_feet`.
- Standard G1 `model_1499.pt` is now included as
  `models/standard_g1/model_1499.pt`. The standard G1 task/config is still read
  from `/workspace/projects/g1_spherical_feet` for comparison unless copied into
  this trimmed distribution later.
- Reward weights should be treated as source-config facts only where explicitly
  listed above. For complete details, inspect the source config.
- The compared results are affected by reward design, curriculum, command
  sampling, foot morphology, contact model, checkpoint selection, and evaluation
  conditions.
- URDF conversion was attempted only as a tool check in this restored
  environment. The converter was unavailable, so no URDF was generated or
  fabricated.
- USD files were not edited while producing these notes.

## 11. Reproduction Pointers

Fixed roller 100m batch eval:

```bash
cd /workspace/g1_100m_fastest_model_5499_20260607
source /workspace/envs/env_isaaclab/bin/activate
bash bin/run_batch_100m_eval.sh
```

Overlay video generation uses `scripts/record_100m_distance_overlay.py`. The
current script records real Isaac Lab frames, burns the distance overlay from
the simulation trace, and writes 50fps real-time simulation MP4s when
`env.step_dt=0.02`.

Fixed roller overlay output:

```text
videos/comparison_100m/fixed_roller_model_5499_100m_overlay_best_env.mp4
```

Standard G1 overlay output:

```text
videos/comparison_100m/standard_g1_model_1499_100m_overlay_best_env.mp4
```

Primary logs and summaries:

```text
logs/reproduced_batch_100m_eval/distance_target_eval_summary.csv
logs/comparison_100m/overlay_video_comparison_summary.csv
logs/comparison_100m/overlay_video_comparison_summary.json
logs/comparison_100m/overlay_video_duration_verification.json
/workspace/projects/g1_spherical_feet/logs/standard_g1_compare/fixed_roller_vs_standard_g1_plateau_summary.csv
/workspace/projects/g1_spherical_feet/logs/standard_g1_compare/fixed_roller_vs_standard_g1_plateau_summary.json
```

## 12. Summary

- Fixed roller feet G1 `model_5499.pt` is faster over 100m.
- Standard G1 `model_1499.pt` is more stable over 500m.
- Faster standard checkpoints such as `model_2000.pt` show that speed can be
  gained at the cost of long-distance stability.
- The reward design encourages forward progress and propulsion while safety
  guards prevent invalid collapse/contact solutions.
- The comparison suggests both reward/curriculum design and foot morphology are
  important to the final behavior.

## Primary References Read

- `README.md`
- `README_reward_design.md` before replacement
- `reward_design.py`
- `source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/flat_env_cfg.py`
- `source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/__init__.py`
- `source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/agents/rsl_rl_ppo_cfg.py`
- `logs/comparison_100m/record_vs_eval_condition_diff.md`
- `logs/comparison_100m/overlay_video_comparison_summary.csv`
- `logs/comparison_100m/overlay_video_comparison_summary.json`
- `logs/comparison_100m/overlay_video_duration_verification.json`
- `logs/reproduced_batch_100m_eval/distance_target_eval_summary.csv`
- `/workspace/projects/g1_spherical_feet/README_WORKLOG.md`
- `/workspace/projects/g1_spherical_feet/source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/flat_env_cfg.py`
- `/workspace/projects/g1_spherical_feet/source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/__init__.py`
- `/workspace/projects/g1_spherical_feet/source/g1_spherical_feet/g1_spherical_feet/tasks/locomotion/velocity/config/g1_spherical_feet/agents/rsl_rl_ppo_cfg.py`
- `/workspace/projects/g1_spherical_feet/logs/standard_g1_compare/fixed_roller_vs_standard_g1_plateau_summary.csv`
- `/workspace/projects/g1_spherical_feet/logs/standard_g1_compare/fixed_roller_vs_standard_g1_plateau_summary.json`
