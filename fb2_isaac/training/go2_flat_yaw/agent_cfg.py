"""PPO (rsl_rl) config: Isaac Lab's ``UnitreeGo2FlatPPORunnerCfg`` with a fixed 1500-iteration budget and seed 42."""

from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class FB2Go2FlatYawPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """Task-default PPO hyperparameters; only the run length, the seed and the log folder name are set here."""

    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.max_iterations = 1500
        self.experiment_name = "fb2_go2_flat_yaw"
