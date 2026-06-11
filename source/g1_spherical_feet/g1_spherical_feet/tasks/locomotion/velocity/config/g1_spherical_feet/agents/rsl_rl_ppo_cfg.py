"""RSL-RL config matching packaged fixed-roller G1 model_5499.pt."""

from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg


@configclass
class G1FixedRollerFullWalkPPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "g1_fixed_roller_full_walk"
        self.run_name = "full_walk"
        self.max_iterations = 1000
        self.save_interval = 100
        self.num_steps_per_env = 24
        self.policy.actor_hidden_dims = [256, 256]
        self.policy.critic_hidden_dims = [256, 256]
        self.policy.init_noise_std = 1.0
        self.algorithm.num_learning_epochs = 4
        self.algorithm.num_mini_batches = 4


@configclass
class G1FixedRollerDistanceEndurancePPORunnerCfg(G1FixedRollerFullWalkPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "g1_fixed_roller_distance_endurance"
        self.run_name = "distance_endurance_from_dynamic4500"
        self.max_iterations = 1000
        self.save_interval = 250
        self.policy.init_noise_std = 0.9
