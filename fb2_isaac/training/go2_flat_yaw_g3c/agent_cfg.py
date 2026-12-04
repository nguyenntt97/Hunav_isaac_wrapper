"""PPO (rsl_rl) runner configs for G3c and G3d (1500 iterations, seed 42)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg

from .symmetry import compute_symmetric_states


@configclass
class FB2Go2FlatYawG3cPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.seed = 42
        self.max_iterations = 1500
        self.experiment_name = "fb2_go2_flat_yaw_g3c"


@configclass
class FB2Go2FlatYawG3dPPORunnerCfg(FB2Go2FlatYawG3cPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "fb2_go2_flat_yaw_g3d"
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            data_augmentation_func=compute_symmetric_states,
        )
