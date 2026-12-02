"""G3 flat-terrain Unitree Go2 velocity tasks with HuNav-aligned config, capped feet_air_time, and optional hip term.

Importing this package registers two Gym tasks:
  - ``FB2-Velocity-Flat-Go2-Yaw-G3a-v0``: HuNav-aligned config + capped ``feet_air_time`` + 20 % pure in-place yaw.
  - ``FB2-Velocity-Flat-Go2-Yaw-G3b-v0``: G3a + swing-gated, sign-aligned, capped hip abduction velocity term.
"""

import gymnasium as gym

TASK_ID_G3A = "FB2-Velocity-Flat-Go2-Yaw-G3a-v0"
TASK_ID_G3B = "FB2-Velocity-Flat-Go2-Yaw-G3b-v0"

if TASK_ID_G3A not in gym.registry:
    gym.register(
        id=TASK_ID_G3A,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:FB2Go2FlatYawG3aEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:FB2Go2FlatYawG3aPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

if TASK_ID_G3B not in gym.registry:
    gym.register(
        id=TASK_ID_G3B,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:FB2Go2FlatYawG3bEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:FB2Go2FlatYawG3bPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
