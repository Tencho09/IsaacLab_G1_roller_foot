"""Gym registration needed to replay fixed-roller G1 model_5499.pt."""

import gymnasium as gym

from . import agents


gym.register(
    id="Isaac-Velocity-Flat-G1-FixedRoller-DistanceEndurance-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:G1FixedRollerDistanceEnduranceFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1FixedRollerDistanceEndurancePPORunnerCfg",
    },
)
