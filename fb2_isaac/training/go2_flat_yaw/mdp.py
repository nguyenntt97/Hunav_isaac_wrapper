"""The two task changes: an in-place yaw share in the commands and a yaw-aware gate for ``feet_air_time``.

``feet_air_time_xy_or_yaw`` is adapted from Isaac Lab 3.0.0
(``isaaclab_tasks/core/velocity/mdp/rewards.py:feet_air_time``, Copyright (c) 2022-2026, The Isaac Lab Project
Developers, BSD-3-Clause); only the command gate differs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .env_cfg import InPlaceYawVelocityCommandCfg


class InPlaceYawVelocityCommand(UniformVelocityCommand):
    """``UniformVelocityCommand`` in which a fixed share of the environments turns in place.

    At every resampling an environment is exactly one of:

    * standing (probability ``rel_standing_envs``, unchanged): command = (0, 0, 0);
    * in-place yaw (probability ``rel_inplace_yaw_envs``): vx = vy = 0, wz ~ U(``ranges.ang_vel_z``), held until the
      next resampling. The heading controller is switched off for it, so it cannot overwrite wz;
    * normal (the rest): the unchanged parent behaviour.
    """

    cfg: InPlaceYawVelocityCommandCfg

    def __init__(self, cfg: InPlaceYawVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_inplace_yaw_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # The standing flag is drawn first (parent). Condition on "not standing" so that the overall share is exactly
        # rel_inplace_yaw_envs and the standing share stays untouched.
        self._p_inplace_if_not_standing = cfg.rel_inplace_yaw_envs / (1.0 - cfg.rel_standing_envs)
        if not 0.0 <= self._p_inplace_if_not_standing <= 1.0:
            raise ValueError("rel_inplace_yaw_envs + rel_standing_envs must be within [0, 1].")

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        draw = torch.rand(ids.numel(), device=self.device) < self._p_inplace_if_not_standing
        in_place = draw & ~self.is_standing_env[ids]
        self.is_inplace_yaw_env[ids] = in_place
        ids = ids[in_place]
        # wz keeps the value the parent drew from U(ranges.ang_vel_z)
        self.vel_command_b[ids, :2] = 0.0
        self.is_heading_env[ids] = False


def feet_air_time_xy_or_yaw(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """``feet_air_time`` that is active for linear OR yaw commands.

    Upstream gate: ``||(vx, vy)|| > 0.1``. Here: ``||(vx, vy)|| > command_threshold`` or ``|wz| > command_threshold``.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :2], dim=1) > command_threshold
    turning = torch.abs(command[:, 2]) > command_threshold
    return reward * (moving | turning)
