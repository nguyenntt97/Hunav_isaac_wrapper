"""Reward terms for the G3 Go2 flat-terrain in-place yaw tasks (G3a and G3b)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def feet_air_time_capped_xy_or_yaw(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.20,
    max_air_time: float = 0.45,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Touchdown air-time reward capped at ``max_air_time`` and active for linear OR yaw commands.

    On touchdown (``first_contact``), each foot contributes ``min(last_air_time, max_air_time) - threshold``.
    Active when ``||(vx, vy)|| > command_threshold`` OR ``|wz| > command_threshold``.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    capped_air_time = torch.clamp(last_air_time, max=max_air_time)
    reward = torch.sum((capped_air_time - threshold) * first_contact, dim=1)
    command = env.command_manager.get_command(command_name)
    moving = torch.linalg.norm(command[:, :2], dim=1) > command_threshold
    turning = torch.abs(command[:, 2]) > command_threshold
    return reward * (moving | turning).to(reward.dtype)


def hip_abduction_swing_yaw(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    hip_signs_pos_wz: Sequence[float],
    wz_threshold: float = 0.15,
    contact_force_threshold: float = 0.5,
    max_air_time: float = 0.45,
    max_hip_vel: float = 1.5,
) -> torch.Tensor:
    """Swing-gated, sign-aligned, capped hip abduction velocity reward during yaw commands.

    r_hip = sum_{i=1..4} I_swing(i) * clip(s_i(wz_cmd) * qd_hip_i, 0.0, max_hip_vel)
    active only when ``|wz_cmd| > wz_threshold``, where:
      - ``I_swing(i) = (||f_contact(i)|| < contact_force_threshold) & (current_air_time(i) < max_air_time)``
      - ``s_i(wz_cmd) = sign(wz_cmd) * hip_signs_pos_wz[i]``

    ``asset_cfg.joint_ids`` and ``sensor_cfg.body_ids`` must both be in ``(FL, FR, RL, RR)`` order
    (enforced via ``preserve_order=True``).
    """
    robot = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    command = env.command_manager.get_command(command_name)
    wz_cmd = command[:, 2]
    active = torch.abs(wz_cmd) > wz_threshold

    net_forces = contact_sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids, :]
    force_norm = torch.linalg.norm(net_forces, dim=-1)
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    in_swing = (force_norm < contact_force_threshold) & (air_time < max_air_time)

    qd_hip = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    signs_pos = torch.as_tensor(hip_signs_pos_wz, dtype=qd_hip.dtype, device=qd_hip.device).unsqueeze(0)
    s_i = torch.sign(wz_cmd).unsqueeze(1) * signs_pos

    aligned_vel = torch.clamp(s_i * qd_hip, min=0.0, max=max_hip_vel)
    reward = torch.sum(in_swing.to(qd_hip.dtype) * aligned_vel, dim=1)
    return reward * active.to(qd_hip.dtype)
