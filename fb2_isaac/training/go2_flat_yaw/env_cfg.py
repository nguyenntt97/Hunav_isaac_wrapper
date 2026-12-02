"""Environment config of ``FB2-Velocity-Flat-Go2-Yaw-v0``.

Parent: Isaac Lab 3.0.0 ``UnitreeGo2FlatEnvCfg`` (task ``Isaac-Velocity-Flat-UnitreeGo2``). Everything that is not
listed below is inherited unchanged (rewards and weights, observations, events, terminations, number of environments).

Task changes (two):
  1. ``feet_air_time`` is active when ``||(vx, vy) cmd|| > 0.1`` OR ``|wz cmd| > 0.1`` (upstream: linear only).
  2. 20 % of the environments get pure in-place yaw commands (vx = vy = 0, wz ~ U(-1, 1)); ``rel_standing_envs`` stays
     0.02; the other 78 % keep the upstream sampling.

Deployment pins (no task change; they make the trained robot identical to the one in ``backends/robot_go2.py``):
  * physics backend: Isaac Sim PhysX (the 3.0 default of this task is Newton / MuJoCo-Warp), 200 Hz, decimation 4;
  * robot USD: the Isaac Sim 6.2 ``Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd``;
  * actuators: explicit DC motor, kp 25, kd 0.5, effort 23.5, saturation 23.5, velocity 30 for all 12 joints, armature
    0, friction 0 (the 3.0 asset default uses per-joint limits), executed by Isaac Lab's explicit actuator path;
  * spawn properties (same values) as the plain ``*PropertiesCfg`` classes instead of 3.0's schema fragments: fragments
    are exported to env.yaml as a list / with a ``func`` key, and Isaac Sim 6.2's ``RobotPolicyRunner`` (which authors
    these blocks on the USD stage) accepts neither.
"""

from __future__ import annotations

from dataclasses import fields

from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg, PhysxRigidBodyPropertiesCfg

from isaaclab.actuators import DCMotorCfg
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

from . import mdp

GO2_USD_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/"
    "Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
)
"""Robot asset; the same file ``backends/robot_go2.py`` resolves in Isaac Sim 6.2."""

REL_INPLACE_YAW_ENVS = 0.20
"""Share of the environments with a pure in-place yaw command (change 2)."""


@configclass
class InPlaceYawVelocityCommandCfg(UniformVelocityCommandCfg):
    """Uniform velocity command with an extra share of pure in-place yaw environments."""

    class_type: type = mdp.InPlaceYawVelocityCommand

    rel_inplace_yaw_envs: float = 0.0
    """Probability (per resampling) of a pure in-place yaw command. Disjoint from ``rel_standing_envs``."""


def _with_inplace_yaw(base: UniformVelocityCommandCfg, rel_inplace_yaw_envs: float) -> InPlaceYawVelocityCommandCfg:
    """Return ``base`` as an :class:`InPlaceYawVelocityCommandCfg`, every other field copied unchanged."""
    cfg = InPlaceYawVelocityCommandCfg(asset_name=base.asset_name, resampling_time_range=base.resampling_time_range)
    for field in fields(base):
        if field.name != "class_type":
            setattr(cfg, field.name, getattr(base, field.name))
    cfg.rel_inplace_yaw_envs = rel_inplace_yaw_envs
    return cfg


@configclass
class FB2Go2FlatYawEnvCfg(UnitreeGo2FlatEnvCfg):
    """Isaac Lab's flat Go2 velocity task + in-place yaw (see the module docstring)."""

    def __post_init__(self):
        super().__post_init__()

        # ---------------------------------------------------------------- task change 1: feet_air_time gate
        self.rewards.feet_air_time.func = mdp.feet_air_time_xy_or_yaw
        # ---------------------------------------------------------------- task change 2: in-place yaw share
        self.commands.base_velocity = _with_inplace_yaw(self.commands.base_velocity, REL_INPLACE_YAW_ENVS)

        # ---------------------------------------------------------------- deployment pins
        # physics backend, rate and decimation (the task's own PhysX preset, not a new set of PhysX options)
        self.sim.physics = self.sim.physics.isaacsim_physx
        assert isinstance(self.sim.physics, PhysxCfg)
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        # robot asset
        self.scene.robot.spawn.usd_path = GO2_USD_URL
        self.scene.robot.spawn.rigid_props = PhysxRigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        )
        self.scene.robot.spawn.articulation_props = PhysxArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        )
        # actuators. The effort / velocity limits are given under the 3.0 names and under the older names: Isaac Lab
        # requires both to agree, and Isaac Sim 6.2's PolicyEnvConfig only reads the older names from env.yaml.
        self.sim.use_newton_actuators = False
        self.scene.robot.actuators = {
            "base_legs": DCMotorCfg(
                joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
                actuator_effort_limit=23.5,
                effort_limit=23.5,
                saturation_effort=23.5,
                actuator_velocity_limit=30.0,
                velocity_limit=30.0,
                stiffness=25.0,
                damping=0.5,
                armature=0.0,
                friction=0.0,
            )
        }
