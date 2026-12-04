"""Environment configs for G3c (worst-foot stance penalty + friction randomization) and G3d (G3c + symmetry)."""

from __future__ import annotations

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..go2_flat_yaw_g3.env_cfg import FB2Go2FlatYawG3bEnvCfg, UnitreeGo2G3bRewards
from . import mdp as mdp_g3c


@configclass
class UnitreeGo2G3cRewards(UnitreeGo2G3bRewards):
    """G3b rewards plus the clamped worst-foot stance duration penalty."""

    worst_foot_stance = RewTerm(
        func=mdp_g3c.worst_foot_stance_penalty,
        weight=-0.50,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["FL_foot", "FR_foot", "RL_foot", "RR_foot"],
                preserve_order=True,
            ),
            "stance_threshold": 0.50,
            "max_excess": 1.0,
            "command_threshold": 0.1,
        },
    )


@configclass
class FB2Go2FlatYawG3cEnvCfg(FB2Go2FlatYawG3bEnvCfg):
    """G3c: G3b + clamped worst-foot stance penalty + robot-link friction randomization."""

    rewards: UnitreeGo2G3cRewards = UnitreeGo2G3cRewards()

    def __post_init__(self):
        super().__post_init__()

        # Floor material stays fixed at 1.0 / 1.0 under multiply combine mode
        assert self.scene.terrain.physics_material.static_friction == 1.0
        assert self.scene.terrain.physics_material.dynamic_friction == 1.0
        assert self.scene.terrain.physics_material.friction_combine_mode == "multiply"
        assert self.sim.physics_material.friction_combine_mode == "multiply"

        # Robot-link physics material randomization (effective mu = mu_robot under multiply)
        self.events.physics_material.params["static_friction_range"] = (0.60, 1.10)
        self.events.physics_material.params["dynamic_friction_range"] = (0.50, 0.95)
        self.events.physics_material.params["restitution_range"] = (0.0, 0.0)
        self.events.physics_material.params["num_buckets"] = 64
        self.events.physics_material.params["make_consistent"] = True


@configclass
class FB2Go2FlatYawG3dEnvCfg(FB2Go2FlatYawG3cEnvCfg):
    """G3d: identical environment to G3c; paired with left-right symmetry augmentation in PPO."""
