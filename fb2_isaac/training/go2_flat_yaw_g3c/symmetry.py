"""Left-right (sagittal X-Z plane) symmetry augmentation for Unitree Go2 flat velocity tasks.

All joint index permutations and sign flips are resolved dynamically from ``robot.data.joint_names``
(never hardcoded slices), and the 48-dim observation layout is verified against the environment's
``observation_manager`` on first use.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = [
    "EXPECTED_OBS_TERMS",
    "EXPECTED_OBS_DIMS",
    "build_go2_joint_mirror_map",
    "mirror_go2_actions",
    "mirror_go2_obs",
    "compute_symmetric_states",
]

EXPECTED_OBS_TERMS: tuple[str, ...] = (
    "base_lin_vel",
    "base_ang_vel",
    "projected_gravity",
    "velocity_commands",
    "joint_pos",
    "joint_vel",
    "actions",
)
EXPECTED_OBS_DIMS: tuple[int, ...] = (3, 3, 3, 3, 12, 12, 12)

_LR_PREFIX_SWAP = {
    "FL_": "FR_",
    "FR_": "FL_",
    "RL_": "RR_",
    "RR_": "RL_",
}

# Cache resolved (perm, signs) per (joint_names_tuple, device_str, dtype)
_MIRROR_CACHE: dict[tuple[tuple[str, ...], str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_VERIFIED_ENV_IDS: set[int] = set()


def build_go2_joint_mirror_map(joint_names: Sequence[str]) -> tuple[list[int], list[float]]:
    """Build left-right joint mirror permutation and sign flips from ``robot.data.joint_names``.

    Swaps ``FL <-> FR`` and ``RL <-> RR``. Under sagittal X-Z mirroring (``+Y <-> -Y``):
      - ``*_hip_joint`` (abduction around +X) flips sign (``-1.0``);
      - ``*_thigh_joint`` and ``*_calf_joint`` (pitch around +Y) keep sign (``+1.0``).
    """
    names = list(joint_names)
    if len(names) != 12:
        raise ValueError(f"Expected 12 Go2 joints, got {len(names)}: {names}")
    name_to_idx = {name: i for i, name in enumerate(names)}
    perm: list[int] = []
    signs: list[float] = []
    for name in names:
        prefix = name[:3]
        if prefix not in _LR_PREFIX_SWAP:
            raise ValueError(f"Unexpected Go2 joint prefix in '{name}'")
        mirror_name = _LR_PREFIX_SWAP[prefix] + name[3:]
        if mirror_name not in name_to_idx:
            raise ValueError(f"Mirror joint '{mirror_name}' not found in {names}")
        perm.append(name_to_idx[mirror_name])
        if name.endswith("_hip_joint"):
            signs.append(-1.0)
        elif name.endswith("_thigh_joint") or name.endswith("_calf_joint"):
            signs.append(1.0)
        else:
            raise ValueError(f"Unexpected Go2 joint suffix in '{name}'")
    # Verify exact involution on indices and signs
    for i in range(12):
        j = perm[i]
        if perm[j] != i or signs[i] * signs[j] != 1.0:
            raise RuntimeError(f"Joint mirror map is not an involution at index {i} ({names[i]})")
    return perm, signs


def _get_raw_env(env) -> ManagerBasedRLEnv:
    return env.unwrapped if hasattr(env, "unwrapped") else env


def _get_joint_names(raw_env: ManagerBasedRLEnv) -> tuple[str, ...]:
    robot = raw_env.scene["robot"]
    names = getattr(robot.data, "joint_names", None)
    if names is None:
        names = robot.joint_names
    return tuple(names)


def _verify_obs_layout(raw_env: ManagerBasedRLEnv) -> None:
    env_id = id(raw_env)
    if env_id in _VERIFIED_ENV_IDS:
        return
    om = raw_env.observation_manager
    terms = tuple(om.active_terms["policy"])
    dims = tuple(int(d[0]) for d in om.group_obs_term_dim["policy"])
    if terms != EXPECTED_OBS_TERMS or dims != EXPECTED_OBS_DIMS:
        raise ValueError(
            f"Go2 symmetry expects policy obs terms {EXPECTED_OBS_TERMS} with dims {EXPECTED_OBS_DIMS}, "
            f"got {terms} with dims {dims}"
        )
    _VERIFIED_ENV_IDS.add(env_id)


def _get_mirror_tensors(
    raw_env: ManagerBasedRLEnv, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    joint_names = _get_joint_names(raw_env)
    key = (joint_names, str(device), dtype)
    cached = _MIRROR_CACHE.get(key)
    if cached is not None:
        return cached
    perm_list, sign_list = build_go2_joint_mirror_map(joint_names)
    perm_t = torch.tensor(perm_list, dtype=torch.long, device=device)
    sign_t = torch.tensor(sign_list, dtype=dtype, device=device)
    _MIRROR_CACHE[key] = (perm_t, sign_t)
    return perm_t, sign_t


def mirror_go2_actions(actions: torch.Tensor, perm: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Mirror a ``(..., 12)`` Go2 joint action/position/velocity tensor across the sagittal X-Z plane."""
    return actions[..., perm] * signs


def mirror_go2_obs(obs_tensor: torch.Tensor, perm: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Mirror a ``(..., 48)`` Go2 flat-velocity observation tensor across the sagittal X-Z plane."""
    if obs_tensor.shape[-1] != 48:
        raise ValueError(f"Expected 48-dim Go2 observation, got shape {tuple(obs_tensor.shape)}")
    out = obs_tensor.clone()
    # base_lin_vel (0:3): [+vx, -vy, +vz]
    out[..., 1] = -out[..., 1]
    # base_ang_vel (3:6): [-wx, +wy, -wz]
    out[..., 3] = -out[..., 3]
    out[..., 5] = -out[..., 5]
    # projected_gravity (6:9): [+gx, -gy, +gz]
    out[..., 7] = -out[..., 7]
    # velocity_commands (9:12): [+vx, -vy, -wz]
    out[..., 10] = -out[..., 10]
    out[..., 11] = -out[..., 11]
    # joint_pos_rel (12:24), joint_vel_rel (24:36), last_action (36:48)
    out[..., 12:24] = mirror_go2_actions(obs_tensor[..., 12:24], perm, signs)
    out[..., 24:36] = mirror_go2_actions(obs_tensor[..., 24:36], perm, signs)
    out[..., 36:48] = mirror_go2_actions(obs_tensor[..., 36:48], perm, signs)
    return out


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Augment observations and actions with left-right mirrored copies for rsl_rl PPO."""
    raw_env = _get_raw_env(env)
    _verify_obs_layout(raw_env)

    obs_aug: TensorDict | None = None
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for key in obs.keys():
            val = obs[key]
            if isinstance(val, torch.Tensor) and val.shape[-1] == 48:
                perm, signs = _get_mirror_tensors(raw_env, val.device, val.dtype)
                obs_aug[key][:batch_size] = val
                obs_aug[key][batch_size : 2 * batch_size] = mirror_go2_obs(val, perm, signs)
            else:
                raise ValueError(
                    f"Unsupported observation entry '{key}' with shape {getattr(val, 'shape', type(val))}"
                )

    actions_aug: torch.Tensor | None = None
    if actions is not None:
        batch_size = actions.shape[0]
        perm, signs = _get_mirror_tensors(raw_env, actions.device, actions.dtype)
        actions_aug = torch.empty((batch_size * 2, actions.shape[1]), device=actions.device, dtype=actions.dtype)
        actions_aug[:batch_size] = actions
        actions_aug[batch_size : 2 * batch_size] = mirror_go2_actions(actions, perm, signs)

    return obs_aug, actions_aug
