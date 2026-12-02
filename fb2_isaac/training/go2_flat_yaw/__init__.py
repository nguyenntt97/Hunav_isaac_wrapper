"""Flat-terrain Unitree Go2 velocity task that also trains pure in-place yaw.

Importing this package registers the Gym task ``FB2-Velocity-Flat-Go2-Yaw-v0``. It is Isaac Lab 3.0's
``Isaac-Velocity-Flat-UnitreeGo2`` (called ``Isaac-Velocity-Flat-Unitree-Go2-v0`` before 3.0) with exactly two changes
(see ``env_cfg.py``) and with the backend, robot asset and actuators pinned to what ``fb2_isaac/backends/robot_go2.py``
deploys.
"""

import gymnasium as gym

TASK_ID = "FB2-Velocity-Flat-Go2-Yaw-v0"

if TASK_ID not in gym.registry:
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:FB2Go2FlatYawEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:FB2Go2FlatYawPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
