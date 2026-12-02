"""PPO (rsl_rl) runner configs for G3a and G3b (task default PPO, 1500 iterations, seed 42)."""

from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class FB2Go2FlatYawG3aPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.max_iterations = 1500
        self.experiment_name = "fb2_go2_flat_yaw_g3a"


@configclass
class FB2Go2FlatYawG3bPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.max_iterations = 1500
        self.experiment_name = "fb2_go2_flat_yaw_g3b"
