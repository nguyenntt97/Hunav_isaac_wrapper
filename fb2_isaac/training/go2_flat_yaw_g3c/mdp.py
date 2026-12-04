"""Reward terms for the G3c / G3d Go2 flat-terrain in-place yaw tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def worst_foot_stance_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    stance_threshold: float = 0.50,
    max_excess: float = 1.0,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Clamped excess stance duration of the single longest-planted foot during active commands.

    Returns ``clamp(max_{f in feet}(current_contact_time_f) - stance_threshold, 0.0, max_excess)``
    when ``||cmd_xy|| > command_threshold`` OR ``|cmd_wz| > command_threshold``, and ``0.0`` otherwise.
    Pair with a negative reward weight (e.g. ``-0.50``) to penalize keeping any foot planted.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    worst_contact_time = torch.max(contact_time, dim=1).values
    excess = torch.clamp(worst_contact_time - stance_threshold, min=0.0, max=max_excess)

    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :2], dim=1) > command_threshold
    turning = torch.abs(command[:, 2]) > command_threshold
    return excess * (moving | turning).to(excess.dtype)
