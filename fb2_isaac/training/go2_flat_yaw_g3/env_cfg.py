"""Environment configs for G3a (HuNav-aligned + capped feet_air_time) and G3b (G3a + swing-gated hip term)."""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2Rewards

from ..go2_flat_yaw.env_cfg import FB2Go2FlatYawEnvCfg
from . import mdp as mdp_g3

#: Verified hip joint velocity signs for +wz (CCW around +Z) in (FL, FR, RL, RR) order.
#: Must be verified by ``check_hip_signs.py`` on go2.usd BEFORE training G3b.
HIP_SIGNS_POS_WZ: tuple[float, float, float, float] = (1.0, 1.0, -1.0, -1.0)


@configclass
class UnitreeGo2G3bRewards(UnitreeGo2Rewards):
    """Go2 rewards plus the swing-gated, sign-aligned, capped hip abduction yaw term (G3b)."""

    hip_abduction_yaw = RewTerm(
        func=mdp_g3.hip_abduction_swing_yaw,
        weight=0.10,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
                preserve_order=True,
            ),
            "hip_signs_pos_wz": HIP_SIGNS_POS_WZ,
            "wz_threshold": 0.15,
            "contact_force_threshold": 0.5,
            "max_air_time": 0.45,
            "max_hip_vel": 1.5,
        },
    )


@configclass
class FB2Go2FlatYawG3aEnvCfg(FB2Go2FlatYawEnvCfg):
    """G3a: HuNav-aligned config + capped feet_air_time (0.20 s / cap 0.45 s) + 20 % pure in-place yaw."""

    def __post_init__(self):
        super().__post_init__()

        # HuNav-aligned config edits
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.base_height_l2 = None
        self.sim.physics.enable_external_forces_every_iteration = False

        # Friction combine mode matches P8 opt-in setting ("multiply")
        assert self.scene.terrain.physics_material.friction_combine_mode == "multiply"
        assert self.sim.physics_material.friction_combine_mode == "multiply"

        # Capped feet_air_time: min(air_time, 0.45) - 0.20, task default weight (0.25), ||v_xy|| > 0.1 OR |wz| > 0.1
        self.rewards.feet_air_time.func = mdp_g3.feet_air_time_capped_xy_or_yaw
        self.rewards.feet_air_time.params["threshold"] = 0.20
        self.rewards.feet_air_time.params["max_air_time"] = 0.45
        self.rewards.feet_air_time.params["command_threshold"] = 0.1


@configclass
class FB2Go2FlatYawG3bEnvCfg(FB2Go2FlatYawG3aEnvCfg):
    """G3b: G3a + swing-gated, sign-aligned, capped hip abduction velocity term (weight 0.10)."""

    rewards: UnitreeGo2G3bRewards = UnitreeGo2G3bRewards()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.hip_abduction_yaw.params["hip_signs_pos_wz"] = HIP_SIGNS_POS_WZ
