# G1 Fixed-Roller 100m Fastest Inference Package

This package is for replaying the fixed-roller G1 `model_5499.pt` checkpoint in a compatible Isaac Lab environment. It contains the checkpoint, the local USD asset used by the task, a minimal Isaac Lab extension registration, and reproducible inference commands.

No training code is required to use this package. The helper scripts run inference only.

## Verified Result In This Package

The copied package log is `logs/distance_target_eval_summary.json` / `.csv`.

- Checkpoint: `models/model_5499.pt`
- Task: `Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0`
- Batch eval label: `baseline_distance5499`
- Batch eval settings: `target_distance=100.0`, `command_speed=1.4`, `num_envs=8`, `seed=42`, `max_steps=2000`
- Batch success: `8/8`, `success_rate=1.0`
- Batch mean 100m time in the copied log: `12.079999923706055 s`
- Batch minimum 100m time in the copied log: `11.100000381469727 s`
- Best batch steps: `555`, with `step_dt=0.02`

Important distinction: `11.100000381469727 s` is the fastest environment in the included 8-env batch log. It is not the batch mean. Older comparison tables may show a different 100m mean such as `12.19 s` when using another evaluation run/settings.

The included videos are single-environment recordings of the same checkpoint and show about `11.34 s` under their recording settings.

## What Is Included

- `models/model_5499.pt`: RSL-RL checkpoint.
- `assets/G1_spherical_feet/G1_spherical_feet.usd`: fixed-roller G1 USD used at runtime.
- `assets/G1_spherical_feet/g1_minimal_source.usd`: source USD copy included with the exported asset set.
- `source/g1_spherical_feet/`: minimal package registration plus the task config needed to load this checkpoint.
- `scripts/evaluate_distance_target.py`: minimal distance-target inference evaluator.
- `scripts/record_inference_fixed_roller.py`: minimal real Isaac Lab video recorder.
- `bin/setup_env.sh`: editable-install helper for the included Isaac Lab extension.
- `bin/run_batch_100m_eval.sh`: reruns the copied 100m batch-eval settings.
- `bin/run_side_100m_video.sh`: recreates a side-follow video.
- `bin/run_rear_100m_video.sh`: recreates a rear-follow video.
- `logs/`: copied result logs from the original evaluation.
- `videos/`: copied example videos.
- `CHECKSUMS.sha256`: checksums for package files.

## URDF / USD Status

The runtime fixed-roller robot asset remains the packaged USD file; no USD files were edited:

```text
assets/G1_spherical_feet/G1_spherical_feet.usd
```

The Isaac Lab code path is:

```text
source/g1_spherical_feet/g1_spherical_feet/robots/g1_spherical_feet.py
```

That file sets `G1_FIXED_ROLLER_CFG.spawn.usd_path` to the fixed-roller USD above. The supplied inference commands do not require URDF.

### USD to URDF Export Retry

Isaac Sim's USD to URDF exporter extension was found and enabled as `isaacsim.asset.exporter.urdf`. The retry script is:

```text
scripts/export_usd_to_urdf_retry.py
```

Logs and machine-readable summary are in:

```text
logs/comparison_100m/usd_to_urdf_export_retry.log
logs/comparison_100m/usd_to_urdf_export_retry_summary.json
```

Export results:

- Standard Unitree G1 export succeeded from the local standard source copy `assets/G1_spherical_feet/g1_minimal_source.usd`. Isaac Lab's `G1_MINIMAL_CFG.spawn.usd_path` was also detected and recorded in the summary.
  - URDF: `assets/urdf/standard_g1/standard_g1.urdf`
  - Meshes: `assets/urdf/standard_g1/meshes/`
  - Validation: 44 links, 43 joints, 49 mesh references, 89 mesh files, no missing mesh references.
- Fixed roller G1 export did not produce a valid URDF. The exporter created an invalid one-link/no-joint URDF for root `/g1`; root candidates `/g1/pelvis`, `pelvis`, and stage default failed because the fixed-roller USD could not be coerced into a URDF kinematic tree. The official `parent_link_is_body_1` retry also failed on `left_hip_pitch_joint` transform inconsistency. No fixed-roller URDF was copied into `assets/urdf/`.

No URDF was hand-written or fabricated. No training, inference, video generation, fallback media generation, item task creation, or USD editing was performed for this export retry.

## Expected Environment

Verified in this pod with:

- Python environment: `/workspace/envs/env_isaaclab`
- Isaac Lab checkout: `/workspace/IsaacLab`
- Isaac Sim runtime visible through the installed Isaac Lab environment
- CUDA device visible to PyTorch and Isaac Lab
- Vulkan GPU path visible to Isaac Sim headless rendering

The package does not bundle Isaac Lab, Isaac Sim, PyTorch, or RSL-RL. Use the Isaac Lab environment that matches the workspace where this checkpoint was produced.

Quick import checks:

```bash
source /workspace/envs/env_isaaclab/bin/activate
python --version
python -c "import torch; print('torch', torch.__version__)"
python -c "import isaaclab; print('isaaclab import OK')"
python -c "import rsl_rl; print('rsl_rl import OK')"
```

## Setup

From the package root:

```bash
cd /workspace/g1_100m_fastest_model_5499_20260607
source /workspace/envs/env_isaaclab/bin/activate
export ISAACLAB_PATH=/workspace/IsaacLab
bash bin/setup_env.sh
```

If Isaac Lab is elsewhere, set `ISAACLAB_PATH` to that checkout before running `bin/setup_env.sh`.

## Re-run The 100m Batch Evaluation

```bash
cd /workspace/g1_100m_fastest_model_5499_20260607
source /workspace/envs/env_isaaclab/bin/activate
export ISAACLAB_PATH=/workspace/IsaacLab
bash bin/setup_env.sh
bash bin/run_batch_100m_eval.sh
```

Output:

```text
logs/reproduced_batch_100m_eval/distance_target_eval_summary.csv
logs/reproduced_batch_100m_eval/distance_target_eval_summary.json
```

Manual equivalent:

```bash
python scripts/evaluate_distance_target.py \
  --task Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0 \
  --checkpoints "$PWD/models/model_5499.pt" \
  --labels baseline_distance5499 \
  --output_dir "$PWD/logs/reproduced_batch_100m_eval" \
  --distances 100 \
  --max_steps 2000 \
  --num_envs 8 \
  --seeds 42 \
  --command_speed 1.4 \
  --headless \
  --device cuda:0
```

## Recreate The Included Videos

Side view:

```bash
cd /workspace/g1_100m_fastest_model_5499_20260607
source /workspace/envs/env_isaaclab/bin/activate
export ISAACLAB_PATH=/workspace/IsaacLab
bash bin/setup_env.sh
bash bin/run_side_100m_video.sh
```

Rear view:

```bash
cd /workspace/g1_100m_fastest_model_5499_20260607
source /workspace/envs/env_isaaclab/bin/activate
export ISAACLAB_PATH=/workspace/IsaacLab
bash bin/setup_env.sh
bash bin/run_rear_100m_video.sh
```

Outputs:

```text
videos/reproduced_distance_target_100m_model5499_follow_side.mp4
videos/reproduced_distance_target_100m_model5499_follow_rear.mp4
```

Manual side-view equivalent:

```bash
python scripts/record_inference_fixed_roller.py \
  --task Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0 \
  --checkpoint "$PWD/models/model_5499.pt" \
  --output_video "$PWD/videos/reproduced_distance_target_100m_model5499_follow_side.mp4" \
  --log_file "$PWD/logs/reproduced_distance_target_100m_model5499_follow_side.log" \
  --num_envs 1 \
  --video_length 900 \
  --follow_camera side \
  --video_fps 30 \
  --command_speed 1.0 \
  --show_goal_line \
  --goal_x 100.0 \
  --headless \
  --device cuda:0
```

## What Was Removed From The Runtime Path

The package runtime path is now limited to the fixed-roller distance-endurance task registration and `model_5499.pt` inference helpers. The previous script entry points contained extra diagnostics and past-experiment task registrations that were not needed to run this checkpoint.

The large `flat_env_cfg.py` remains because it defines the observation/action/reward/termination setup that the checkpoint expects. Replacing it with a hand-written approximation would risk loading the policy with a mismatched environment. The public task registration, runner config, and command scripts have been narrowed to the checkpoint being distributed.

## Notes

- The supplied commands run real Isaac Lab simulation from the packaged USD asset.
- They do not edit USD files.
- They do not train.
- They do not create fallback videos or PNGs.
- `CHECKSUMS.sha256` should be regenerated after any package edit.

## Corrected 100m Overlay Videos

The first generated distance-overlay videos used a single environment and displayed time using video frame rate (`frame / 30fps`). That made the overlay time appear much slower than the Isaac Lab evaluation because the simulation step time is `0.02s` (50 Hz). The corrected videos below use simulation time from the Isaac Lab environment step trace, not wall-clock time or video FPS.

For the corrected run, the recorder was aligned with the existing batch-eval conditions where applicable: `num_envs=8`, `seed=42`, `command_speed=1.4`, fixed x-axis root displacement, the same RSL-RL checkpoint loading path, and no fallback media. A batch-style rollout selected the first environment to reach 100m, then the video camera followed that best reaching env while the distance overlay was burned from that env's recorded trace.

Corrected outputs:

- Fixed roller G1 `model_5499.pt`: `videos/comparison_100m/fixed_roller_model_5499_100m_overlay_best_env.mp4`
  - Best env: `1`
  - 100m sim time: `11.10s`
  - Steps to 100m: `555`
- Standard G1 `model_1499.pt`: `videos/comparison_100m/standard_g1_model_1499_100m_overlay_best_env.mp4`
  - Checkpoint copy: `models/standard_g1/model_1499.pt`
  - Best env: `6`
  - 100m sim time: `15.40s`
  - Steps to 100m: `770`

Trace and summary files:

- `logs/comparison_100m/fixed_roller_model_5499_best_env_distance.csv`
- `logs/comparison_100m/fixed_roller_model_5499_best_env_summary.json`
- `logs/comparison_100m/standard_g1_model_1499_best_env_distance.csv`
- `logs/comparison_100m/standard_g1_model_1499_best_env_summary.json`
- `logs/comparison_100m/overlay_video_comparison_summary.json`
- `logs/comparison_100m/overlay_video_comparison_summary.csv`

No fallback videos or PNGs were used. The videos are real Isaac Lab simulation recordings with distance/time overlay derived from recorded simulation traces.

URDF conversion was retried with Isaac Sim's `isaacsim.asset.exporter.urdf` extension. Standard G1 export succeeded at `assets/urdf/standard_g1/standard_g1.urdf` with meshes in `assets/urdf/standard_g1/meshes/`. Fixed roller export failed validation because the exporter could not coerce the fixed-roller USD into a URDF kinematic tree; no fixed-roller URDF was generated or fabricated. Details are in `logs/comparison_100m/usd_to_urdf_export_retry.log` and `logs/comparison_100m/usd_to_urdf_export_retry_summary.json`.

### Duration-aligned 50fps overlay update

The overlay videos above were regenerated again so that MP4 duration matches simulation time. The recorder now uses `video_fps = 1.0 / env.step_dt`; with `env.step_dt = 0.02s`, the exported videos are 50fps real-time simulation videos. The overlay `Sim time` remains sourced from the recorded Isaac Lab trace.

- Fixed roller G1 `model_5499.pt`: `50.0fps`, `899` frames, MP4 duration `17.98s`, final trace SimTime `18.00s`, duration delta `0.02s`, 100m time `11.10s`, env `1`.
- Standard G1 `model_1499.pt`: `50.0fps`, `899` frames, MP4 duration `17.98s`, final trace SimTime `18.00s`, duration delta `0.02s`, 100m time `15.40s`, env `6`.

Both duration checks are within the `0.05s` tolerance. The G1 head command velocity visualizers, including the blue velocity arrow, are disabled in the recording script via the Isaac Lab command debug-visualization path; no USD files were edited. Verification details are in `logs/comparison_100m/overlay_video_duration_verification.json`.

