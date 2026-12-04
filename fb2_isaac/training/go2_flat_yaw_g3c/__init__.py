"""Flat-terrain Unitree Go2 velocity tasks with worst-foot stance penalty, friction randomization, and symmetry.

Importing this package registers two Gym tasks (leaving existing G2/G3a/G3b tasks unchanged):
  - ``FB2-Velocity-Flat-Go2-Yaw-G3c-v0``: G3b + clamped worst-foot stance penalty + robot-link friction randomization.
  - ``FB2-Velocity-Flat-Go2-Yaw-G3d-v0``: G3c + left-right symmetry data augmentation (rsl_rl).
"""

import gymnasium as gym

TASK_ID_G3C = "FB2-Velocity-Flat-Go2-Yaw-G3c-v0"
TASK_ID_G3D = "FB2-Velocity-Flat-Go2-Yaw-G3d-v0"

if TASK_ID_G3C not in gym.registry:
    gym.register(
        id=TASK_ID_G3C,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:FB2Go2FlatYawG3cEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:FB2Go2FlatYawG3cPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

if TASK_ID_G3D not in gym.registry:
    gym.register(
        id=TASK_ID_G3D,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:FB2Go2FlatYawG3dEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:FB2Go2FlatYawG3dPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
