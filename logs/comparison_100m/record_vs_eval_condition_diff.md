# Record vs Eval Condition Diff

## Summary

The first overlay videos were not actually as slow as reported by the overlay. The overlay script computed time as `frame / video_fps` (`30 fps`), while Isaac Lab rollout time is based on `base_env.step_dt` (`0.02 s`, 50 Hz). Thus fixed roller step 568 is about `11.38 s`, not `18.97 s`; standard G1 step 815 is about `16.32 s`, not `27.20 s`.

## Compared Files

- `scripts/evaluate_distance_target.py`
- `scripts/record_100m_distance_overlay.py`
- `scripts/record_inference_fixed_roller.py`

## Findings

1. Policy mode: all scripts use `runner.get_inference_policy(...)`, so inference policy loading is consistent. No training path is used.
2. Action clipping/scaling: all use `RslRlVecEnvWrapper(..., clip_actions=agent_cfg.clip_actions)`, so action clipping is consistent.
3. Observation normalization: all use the same RSL-RL runner/checkpoint load path; observation handling is runner/env-config driven and consistent.
4. Checkpoint load: all use `runner.load(str(checkpoint))`; only argument names differ.
5. Task/env cfg: fixed roller uses `Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0`; standard uses existing project task `Isaac-Velocity-Flat-G1-Standard-DistanceEndurance-v0`.
6. Command velocity: batch eval default is `command_speed=1.4`; the first overlay script defaulted to `1.0`, and the first commands did not override it. Corrected script defaults to `1.4`.
7. Measurement start: eval measures displacement from reset root position. Corrected recorder also resets, stores initial root x, then records post-step displacement.
8. Distance axis: eval uses `root_pos_w[:, 0] - initial_root[:, 0]`. Corrected recorder uses the same x-axis displacement.
9. Time conversion: eval uses `step * base_env.step_dt`; corrected recorder stores `sim_time_s=(step+1)*base_env.step_dt` for post-step samples. Overlay no longer uses wall-clock or video fps for time.
10. Render wait/fps: rendering affects wall-clock runtime only. Corrected overlay uses sim_time from env step, not wall-clock or mp4 fps.
11. Camera follow: camera is updated before env step at a configurable interval. It can slow wall-clock recording but does not enter sim_time.
12. Single vs batch env: first overlay used `num_envs=1`; batch eval uses `num_envs=8`. Corrected script supports batch rollout with `num_envs=8`.
13. Env selection: first overlay recorded env 0 only. Corrected script dry-runs all envs and selects the fastest reaching env.
14. Batch min vs video: eval reports min over envs; corrected video follows the best reaching env selected under batch-like conditions.

## Root Cause

The largest apparent discrepancy was incorrect overlay time conversion (`video_fps` instead of `env.step_dt`). The remaining condition differences were single-env recording and command speed default mismatch.

## Corrective Action

`record_100m_distance_overlay.py` now supports batch-style best-env selection, sim-time overlay, per-env traces, and JSON summaries while preserving real Isaac Lab recording and avoiding fallback media.
