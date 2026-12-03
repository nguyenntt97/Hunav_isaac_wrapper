"""Opt-in per-policy observation, joint-order, history, and actuator adapters.

Supports running heterogeneous off-the-shelf Unitree Go2 locomotion policies
inside Isaac Sim 6.2 without altering the default ``RobotPolicyRunner`` path
used by existing flat-terrain checkpoints.

Every adapter preserves the policy's own training interface:
  - Observation term list, order, per-term scales, optional clipping, and
    synthetic flat-floor height scan for rough-terrain policies.
  - Multi-frame observation history buffer (e.g. HIMLoco 6-frame newest-first
    time-priority stacking, pre-filled at reset with the standing observation).
  - Joint ordering permutation between the policy's joint order and PhysX
    breadth-first DOF order (``GO2_PHYSX_JOINT_NAMES``).
  - Per-joint default pose, per-joint action scale, action clipping, control
    rate (``physics_dt``, ``decimation``), and explicit actuator law (4-quadrant
    DC motor torque-speed clamp vs symmetric PD torque clamp).
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

#: PhysX articulation breadth-first DOF order of Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd.
PHYSX_GO2_JOINT_NAMES: Tuple[str, ...] = (
    "FL_hip_joint",
    "FR_hip_joint",
    "RL_hip_joint",
    "RR_hip_joint",
    "FL_thigh_joint",
    "FR_thigh_joint",
    "RL_thigh_joint",
    "RR_thigh_joint",
    "FL_calf_joint",
    "FR_calf_joint",
    "RL_calf_joint",
    "RR_calf_joint",
)

#: Leg-grouped (FL, FR, RL, RR) joint order used by Isaac Gym / HIMLoco via rl_sar.
HIMLOCO_GO2_JOINT_NAMES: Tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)


def compute_sha256(path: str) -> str:
    """Return lowercase hexadecimal SHA-256 of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _expand_per_joint(value: float | Sequence[float], n: int = 12) -> np.ndarray:
    if isinstance(value, (int, float)):
        return np.full((n,), float(value), dtype=np.float64)
    arr = np.asarray(list(value), dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"Expected scalar or length-{n} sequence, got shape {arr.shape}")
    return arr


def explicit_pd_torque_numpy(
    q: Sequence[float],
    qd: Sequence[float],
    target_q: Sequence[float],
    kp: float | Sequence[float],
    kd: float | Sequence[float],
    torque_limit: float | Sequence[float],
) -> np.ndarray:
    """Symmetric PD effort with torque clamp (Isaac Gym / rl_sar ``_compute_torques``)."""
    q_arr = np.asarray(q, dtype=np.float64)
    qd_arr = np.asarray(qd, dtype=np.float64)
    tgt_arr = np.asarray(target_q, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    tlim = np.asarray(torque_limit, dtype=np.float64)
    raw = kp_arr * (tgt_arr - q_arr) - kd_arr * qd_arr
    return np.clip(raw, -tlim, tlim)


def dcmotor_torque_numpy(
    q: Sequence[float],
    qd: Sequence[float],
    target_q: Sequence[float],
    kp: float | Sequence[float],
    kd: float | Sequence[float],
    effort_limit: float | Sequence[float],
    velocity_limit: float | Sequence[float],
    saturation_effort: float | Sequence[float],
) -> np.ndarray:
    """Explicit PD + four-quadrant DC motor torque-speed clamp (Isaac Lab ``DCMotor``)."""
    q_arr = np.asarray(q, dtype=np.float64)
    qd_arr = np.asarray(qd, dtype=np.float64)
    tgt_arr = np.asarray(target_q, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    elim = np.asarray(effort_limit, dtype=np.float64)
    vlim = np.asarray(velocity_limit, dtype=np.float64)
    sat = np.asarray(saturation_effort, dtype=np.float64)
    raw = kp_arr * (tgt_arr - q_arr) - kd_arr * qd_arr
    max_effort = np.minimum(sat * (1.0 - qd_arr / vlim), elim)
    min_effort = np.maximum(sat * (-1.0 - qd_arr / vlim), -elim)
    return np.clip(raw, min_effort, max_effort)


def compute_flat_floor_height_scan(
    base_z_m: float,
    *,
    num_points: int = 187,
    floor_z_m: float = 0.0,
    offset_m: float = 0.5,
    clip_range: Tuple[float, float] = (-1.0, 1.0),
) -> np.ndarray:
    """Exact flat-floor Isaac Lab ``mdp.height_scan`` observation.

    From ``isaaclab/envs/mdp/observations.py:height_scan`` and
    ``isaaclab_tasks/.../velocity_env_cfg.py``:
      ``height_scan = clip(sensor.data.pos_w[:, 2] - ray_hits_w[..., 2] - offset, lo, hi)``
    where ``sensor.data.pos_w[:, 2] == base_pos_w[:, 2]`` (the 20 m ray-caster
    start offset is added only to local ray starts, not to ``pos_w``),
    ``ray_hits_w[..., 2] == floor_z_m`` everywhere on a flat floor,
    ``offset = 0.5 m``, and ``clip = (-1.0, 1.0)``.
    """
    val = float(np.clip(float(base_z_m) - float(floor_z_m) - float(offset_m), clip_range[0], clip_range[1]))
    return np.full((int(num_points),), val, dtype=np.float32)


def build_joint_permutation(
    policy_joint_names: Sequence[str],
    physx_joint_names: Sequence[str] = PHYSX_GO2_JOINT_NAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return index arrays ``(policy_to_physx, physx_to_policy)``.

    - ``q_policy = q_physx[policy_to_physx]``
    - ``q_physx = q_policy[physx_to_policy]``
    """
    if len(policy_joint_names) != len(physx_joint_names):
        raise ValueError(
            f"Joint count mismatch: policy has {len(policy_joint_names)}, physx has {len(physx_joint_names)}"
        )
    if set(policy_joint_names) != set(physx_joint_names):
        raise ValueError(
            f"Joint name set mismatch: policy={policy_joint_names}, physx={physx_joint_names}"
        )
    physx_index = {name: i for i, name in enumerate(physx_joint_names)}
    policy_index = {name: i for i, name in enumerate(policy_joint_names)}
    p2x = np.array([physx_index[name] for name in policy_joint_names], dtype=np.int64)
    x2p = np.array([policy_index[name] for name in physx_joint_names], dtype=np.int64)
    return p2x, x2p


class ObservationHistoryBuffer:
    """Exact NumPy equivalent of ``rl_sar`` ``ObservationBuffer``.

    Verified against ``fan-ziqi/rl_sar``
    ``src/rl_sar/library/core/observation_buffer/observation_buffer.cpp``:
      - ``reset(obs)`` copies ``obs`` into all ``history_length`` slots
        (standing pre-fill, not zeros).
      - ``insert(obs)`` shifts older frames toward higher indices and places
        ``obs`` at index 0 (newest).
      - ``get_flat()`` with ``history_order="newest_first"`` and
        ``priority="time"`` concatenates ``[slot[0], slot[1], ..., slot[H-1]]``.
    """

    def __init__(
        self,
        obs_dim: int,
        history_length: int = 1,
        *,
        history_order: str = "newest_first",
        priority: str = "time",
    ) -> None:
        if obs_dim <= 0 or history_length <= 0:
            raise ValueError("obs_dim and history_length must be positive")
        if history_order not in ("newest_first", "oldest_first"):
            raise ValueError(f"Unsupported history_order: {history_order!r}")
        if priority != "time":
            raise ValueError(f"Only time-priority history stacking is supported, got {priority!r}")
        self.obs_dim = int(obs_dim)
        self.history_length = int(history_length)
        self.history_order = history_order
        self.priority = priority
        self._buf = np.zeros((self.history_length, self.obs_dim), dtype=np.float32)
        self._initialized = False

    def reset(self, initial_obs: np.ndarray) -> None:
        """Pre-fill all history slots with ``initial_obs``."""
        obs = np.asarray(initial_obs, dtype=np.float32).reshape(self.obs_dim)
        self._buf[:] = obs[None, :]
        self._initialized = True

    def insert(self, new_obs: np.ndarray) -> None:
        """Insert ``new_obs`` as slot 0 (newest), shifting older frames back."""
        obs = np.asarray(new_obs, dtype=np.float32).reshape(self.obs_dim)
        if not self._initialized:
            self.reset(obs)
            return
        if self.history_length > 1:
            self._buf[1:] = self._buf[:-1]
        self._buf[0] = obs

    def get_flat(self) -> np.ndarray:
        """Return flattened history vector of shape ``(history_length * obs_dim,)``."""
        if self.history_order == "newest_first":
            return self._buf.reshape(-1).copy()
        return self._buf[::-1].reshape(-1).copy()


@dataclass
class ObsTermSpec:
    """Single observation term specification."""

    name: str
    scale: float | Sequence[float] = 1.0
    clip: Optional[Tuple[float, float]] = None
    # Height scan fields (used only when name == "height_scan")
    num_points: int = 187
    floor_z_m: float = 0.0
    offset_m: float = 0.5

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | str) -> "ObsTermSpec":
        if isinstance(raw, str):
            return cls(name=raw)
        clip_raw = raw.get("clip")
        clip_val = (float(clip_raw[0]), float(clip_raw[1])) if clip_raw is not None else None
        scale_raw = raw.get("scale", 1.0)
        if isinstance(scale_raw, (list, tuple)):
            scale_val: float | Sequence[float] = [float(x) for x in scale_raw]
        else:
            scale_val = float(scale_raw)
        return cls(
            name=str(raw["name"]),
            scale=scale_val,
            clip=clip_val,
            num_points=int(raw.get("num_points", 187)),
            floor_z_m=float(raw.get("floor_z_m", 0.0)),
            offset_m=float(raw.get("offset_m", 0.5)),
        )


@dataclass
class PolicyAdapterConfig:
    """Complete training-interface configuration for an external Go2 policy."""

    name: str
    model_path: str
    model_format: str = "torchscript"  # "torchscript" | "rsl_rl_checkpoint"
    expected_sha256: Optional[str] = None
    activation: str = "elu"

    policy_joint_names: Tuple[str, ...] = PHYSX_GO2_JOINT_NAMES
    default_dof_pos: Tuple[float, ...] = (
        0.1, -0.1, 0.1, -0.1,
        0.8, 0.8, 1.0, 1.0,
        -1.5, -1.5, -1.5, -1.5,
    )
    action_scale: float | Tuple[float, ...] = 0.25
    clip_obs: Optional[float] = None
    clip_actions_lower: Optional[Tuple[float, ...]] = None
    clip_actions_upper: Optional[Tuple[float, ...]] = None

    obs_terms: Tuple[ObsTermSpec, ...] = field(default_factory=tuple)
    history_length: int = 1
    history_order: str = "newest_first"
    history_priority: str = "time"
    history_prefill: str = "standing_obs"

    actuator_mode: str = "dcmotor"  # "dcmotor" | "pd_clamp"
    kp: float | Tuple[float, ...] = 25.0
    kd: float | Tuple[float, ...] = 0.5
    effort_limit: float | Tuple[float, ...] = 23.5
    saturation_effort: float | Tuple[float, ...] = 23.5
    velocity_limit: float | Tuple[float, ...] = 30.0

    # Robot / DOF physics defaults reproduced in Isaac Sim PhysX
    armature: float = 0.0
    joint_friction: float = 0.0
    robot_static_friction: float = 0.8
    robot_dynamic_friction: float = 0.6
    robot_restitution: float = 0.0
    solver_position_iteration_count: int = 4
    solver_velocity_iteration_count: int = 0
    enabled_self_collisions: bool = False

    physics_dt: float = 0.005
    decimation: int = 4
    command_limits: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (-1.0, 1.0),
        (-1.0, 1.0),
        (-1.0, 1.0),
    )

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any], *, repo_root: Optional[str] = None) -> "PolicyAdapterConfig":
        raw_path = str(cfg["model_path"])
        expanded = os.path.expanduser(os.path.expandvars(raw_path))
        if not os.path.isabs(expanded) and repo_root is not None:
            expanded = os.path.join(repo_root, expanded)

        def _maybe_seq(val: Any) -> float | Tuple[float, ...]:
            if isinstance(val, (list, tuple)):
                return tuple(float(x) for x in val)
            return float(val)

        obs_terms = tuple(ObsTermSpec.from_dict(t) for t in cfg["obs_terms"])
        cmd_lim = tuple(
            (float(lo), float(hi))
            for lo, hi in cfg.get("command_limits", ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
        )
        clip_lo = cfg.get("clip_actions_lower")
        clip_hi = cfg.get("clip_actions_upper")
        return cls(
            name=str(cfg["name"]),
            model_path=os.path.abspath(expanded),
            model_format=str(cfg.get("model_format", "torchscript")),
            expected_sha256=cfg.get("expected_sha256"),
            activation=str(cfg.get("activation", "elu")),
            policy_joint_names=tuple(str(n) for n in cfg.get("policy_joint_names", PHYSX_GO2_JOINT_NAMES)),
            default_dof_pos=tuple(float(x) for x in cfg["default_dof_pos"]),
            action_scale=_maybe_seq(cfg.get("action_scale", 0.25)),
            clip_obs=None if cfg.get("clip_obs") is None else float(cfg["clip_obs"]),
            clip_actions_lower=None if clip_lo is None else tuple(float(x) for x in clip_lo),
            clip_actions_upper=None if clip_hi is None else tuple(float(x) for x in clip_hi),
            obs_terms=obs_terms,
            history_length=int(cfg.get("history_length", 1)),
            history_order=str(cfg.get("history_order", "newest_first")),
            history_priority=str(cfg.get("history_priority", "time")),
            history_prefill=str(cfg.get("history_prefill", "standing_obs")),
            actuator_mode=str(cfg.get("actuator_mode", "dcmotor")),
            kp=_maybe_seq(cfg.get("kp", 25.0)),
            kd=_maybe_seq(cfg.get("kd", 0.5)),
            effort_limit=_maybe_seq(cfg.get("effort_limit", 23.5)),
            saturation_effort=_maybe_seq(cfg.get("saturation_effort", cfg.get("effort_limit", 23.5))),
            velocity_limit=_maybe_seq(cfg.get("velocity_limit", 30.0)),
            armature=float(cfg.get("armature", 0.0)),
            joint_friction=float(cfg.get("joint_friction", 0.0)),
            robot_static_friction=float(cfg.get("robot_static_friction", 0.8)),
            robot_dynamic_friction=float(cfg.get("robot_dynamic_friction", 0.6)),
            robot_restitution=float(cfg.get("robot_restitution", 0.0)),
            solver_position_iteration_count=int(cfg.get("solver_position_iteration_count", 4)),
            solver_velocity_iteration_count=int(cfg.get("solver_velocity_iteration_count", 0)),
            enabled_self_collisions=bool(cfg.get("enabled_self_collisions", False)),
            physics_dt=float(cfg.get("physics_dt", 0.005)),
            decimation=int(cfg.get("decimation", 4)),
            command_limits=cmd_lim,  # type: ignore[arg-type]
        )


def build_rsl_rl_actor_mlp(state_dict: Mapping[str, Any], activation: str = "elu") -> Tuple[Any, List[int]]:
    """Rebuild the deterministic actor MLP from an ``rsl_rl`` ``actor_state_dict``.

    Matches ``src/scripts/export_go2_policy.py:build_actor`` but supports arbitrary
    observation widths (e.g., 48 for Flat Go2 and 235 for Rough Go2).
    """
    import torch

    act_map = {
        "elu": torch.nn.ELU,
        "relu": torch.nn.ReLU,
        "tanh": torch.nn.Tanh,
        "silu": torch.nn.SiLU,
    }
    act_cls = act_map.get(activation.lower())
    if act_cls is None:
        raise ValueError(f"Unsupported activation: {activation!r}")

    # Support both rsl_rl 3.x ("mlp.0.weight") and older ("actor.0.weight") prefixes.
    prefix = None
    for cand in ("mlp.", "actor."):
        if any(k.startswith(cand) and k.endswith(".weight") for k in state_dict):
            prefix = cand
            break
    if prefix is None:
        raise ValueError(f"No mlp.*.weight or actor.*.weight keys in state_dict: {list(state_dict)}")

    weight_keys = sorted(
        (k for k in state_dict if k.startswith(prefix) and k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )
    layers: List[Any] = []
    for idx, wkey in enumerate(weight_keys):
        w = state_dict[wkey]
        b = state_dict[wkey.replace(".weight", ".bias")]
        lin = torch.nn.Linear(int(w.shape[1]), int(w.shape[0]))
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers.append(lin)
        if idx < len(weight_keys) - 1:
            layers.append(act_cls())

    dims = [int(state_dict[weight_keys[0]].shape[1])] + [int(state_dict[k].shape[0]) for k in weight_keys]
    return torch.nn.Sequential(*layers).eval(), dims


def load_adapter_model(
    cfg: PolicyAdapterConfig,
    *,
    device: str = "cpu",
    export_jit_path: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Load and SHA-256 verify a TorchScript or ``rsl_rl`` policy checkpoint."""
    import torch

    if not os.path.isfile(cfg.model_path):
        raise FileNotFoundError(f"Policy model file not found: {cfg.model_path}")
    sha = compute_sha256(cfg.model_path)
    if cfg.expected_sha256 is not None and sha.lower() != cfg.expected_sha256.lower():
        raise ValueError(
            f"Policy SHA-256 mismatch for {cfg.model_path}: got {sha}, expected {cfg.expected_sha256}"
        )

    meta: Dict[str, Any] = {
        "model_path": cfg.model_path,
        "model_format": cfg.model_format,
        "model_sha256": sha,
        "size_bytes": os.path.getsize(cfg.model_path),
    }

    if cfg.model_format == "torchscript":
        model = torch.jit.load(cfg.model_path, map_location=device)
        model.eval()
        return model, meta

    if cfg.model_format == "rsl_rl_checkpoint":
        blob = torch.load(cfg.model_path, map_location="cpu", weights_only=False)
        if "actor_state_dict" in blob:
            sd = blob["actor_state_dict"]
        elif "model_state_dict" in blob:
            sd = blob["model_state_dict"]
        else:
            raise ValueError(f"Checkpoint missing actor_state_dict/model_state_dict: {list(blob.keys())}")
        if any("normalizer" in k.lower() for k in sd):
            raise ValueError(f"Unexpected observation normalizer tensors in {cfg.model_path}: {list(sd.keys())}")
        actor, dims = build_rsl_rl_actor_mlp(sd, activation=cfg.activation)
        scripted = torch.jit.script(actor)
        probe = torch.zeros(1, dims[0], dtype=torch.float32)
        with torch.no_grad():
            drift = float((actor(probe) - scripted(probe)).abs().max().item())
        if drift != 0.0:
            raise RuntimeError(f"TorchScript conversion drift {drift} != 0 for {cfg.model_path}")
        if export_jit_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(export_jit_path)), exist_ok=True)
            scripted.save(export_jit_path)
            meta["exported_jit_path"] = os.path.abspath(export_jit_path)
        meta["layer_dims"] = dims
        meta["checkpoint_iter"] = blob.get("iter")
        scripted = scripted.to(device)
        scripted.eval()
        return scripted, meta

    raise ValueError(f"Unsupported model_format: {cfg.model_format!r}")


class PolicyAdapterController:
    """Stateful per-policy observation, history, action, and actuator controller.

    All joint inputs/outputs at the boundary with Isaac Sim use PhysX DOF order
    (``PHYSX_GO2_JOINT_NAMES``). Internally, observations, default poses, actions,
    and action scales stay in the policy's own ``policy_joint_names`` order.
    """

    def __init__(
        self,
        cfg: PolicyAdapterConfig,
        *,
        model: Any = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.policy_to_physx, self.physx_to_policy = build_joint_permutation(
            cfg.policy_joint_names, PHYSX_GO2_JOINT_NAMES
        )

        # Policy-order vectors
        self.default_dof_pos_policy = _expand_per_joint(cfg.default_dof_pos, 12)
        self.action_scale_policy = _expand_per_joint(cfg.action_scale, 12)
        self.clip_actions_lower_policy = (
            None if cfg.clip_actions_lower is None else _expand_per_joint(cfg.clip_actions_lower, 12)
        )
        self.clip_actions_upper_policy = (
            None if cfg.clip_actions_upper is None else _expand_per_joint(cfg.clip_actions_upper, 12)
        )

        # PhysX-order vectors for articulation setup and explicit torque computation
        self.default_dof_pos_physx = self.default_dof_pos_policy[self.physx_to_policy]
        self.kp_physx = _expand_per_joint(cfg.kp, 12)[self.physx_to_policy]
        self.kd_physx = _expand_per_joint(cfg.kd, 12)[self.physx_to_policy]
        self.effort_limit_physx = _expand_per_joint(cfg.effort_limit, 12)[self.physx_to_policy]
        self.saturation_effort_physx = _expand_per_joint(cfg.saturation_effort, 12)[self.physx_to_policy]
        self.velocity_limit_physx = _expand_per_joint(cfg.velocity_limit, 12)[self.physx_to_policy]

        self.single_obs_dim = self._compute_single_obs_dim()
        self.total_obs_dim = self.single_obs_dim * cfg.history_length
        self.history = ObservationHistoryBuffer(
            self.single_obs_dim,
            cfg.history_length,
            history_order=cfg.history_order,
            priority=cfg.history_priority,
        )

        self.last_action_policy = np.zeros((12,), dtype=np.float64)
        self.target_q_physx = self.default_dof_pos_physx.copy()
        self.model = model
        self.model_meta: Dict[str, Any] = {}

    def _compute_single_obs_dim(self) -> int:
        dim = 0
        for term in self.cfg.obs_terms:
            if term.name in ("base_lin_vel", "base_ang_vel", "projected_gravity", "commands"):
                dim += 3
            elif term.name in ("dof_pos", "dof_vel", "actions"):
                dim += 12
            elif term.name == "height_scan":
                dim += int(term.num_points)
            else:
                raise ValueError(f"Unknown obs term: {term.name!r}")
        return dim

    def load_model(self, *, export_jit_path: Optional[str] = None) -> Dict[str, Any]:
        model, meta = load_adapter_model(self.cfg, device=self.device, export_jit_path=export_jit_path)
        self.model = model
        self.model_meta = meta
        return meta

    def build_single_obs(
        self,
        *,
        base_pos_w: Sequence[float],
        base_lin_vel_b: Sequence[float],
        base_ang_vel_b: Sequence[float],
        projected_gravity_b: Sequence[float],
        command_b: Sequence[float],
        q_physx: Sequence[float],
        qd_physx: Sequence[float],
    ) -> np.ndarray:
        """Assemble one unstacked observation vector in the policy's exact layout."""
        q_pol = np.asarray(q_physx, dtype=np.float64)[self.policy_to_physx]
        qd_pol = np.asarray(qd_physx, dtype=np.float64)[self.policy_to_physx]
        parts: List[np.ndarray] = []

        for term in self.cfg.obs_terms:
            if term.name == "base_lin_vel":
                v = np.asarray(base_lin_vel_b, dtype=np.float64)
            elif term.name == "base_ang_vel":
                v = np.asarray(base_ang_vel_b, dtype=np.float64)
            elif term.name == "projected_gravity":
                v = np.asarray(projected_gravity_b, dtype=np.float64)
            elif term.name == "commands":
                v = np.asarray(command_b, dtype=np.float64)
            elif term.name == "dof_pos":
                v = q_pol - self.default_dof_pos_policy
            elif term.name == "dof_vel":
                v = qd_pol
            elif term.name == "actions":
                v = self.last_action_policy
            elif term.name == "height_scan":
                v = compute_flat_floor_height_scan(
                    float(base_pos_w[2]),
                    num_points=term.num_points,
                    floor_z_m=term.floor_z_m,
                    offset_m=term.offset_m,
                    clip_range=term.clip if term.clip is not None else (-1.0, 1.0),
                ).astype(np.float64)
                parts.append(v.astype(np.float32))
                continue
            else:
                raise ValueError(f"Unknown obs term: {term.name!r}")

            scale = np.asarray(term.scale, dtype=np.float64)
            v = v * scale
            if term.clip is not None:
                v = np.clip(v, term.clip[0], term.clip[1])
            parts.append(v.astype(np.float32))

        obs = np.concatenate(parts, axis=0).astype(np.float32)
        if self.cfg.clip_obs is not None:
            obs = np.clip(obs, -self.cfg.clip_obs, self.cfg.clip_obs)
        return obs

    def reset(
        self,
        *,
        base_pos_w: Sequence[float],
        base_lin_vel_b: Sequence[float],
        base_ang_vel_b: Sequence[float],
        projected_gravity_b: Sequence[float],
        q_physx: Sequence[float],
        qd_physx: Sequence[float],
        command_b: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Reset action memory and pre-fill history with the standing observation."""
        self.last_action_policy = np.zeros((12,), dtype=np.float64)
        self.target_q_physx = self.default_dof_pos_physx.copy()
        obs0 = self.build_single_obs(
            base_pos_w=base_pos_w,
            base_lin_vel_b=base_lin_vel_b,
            base_ang_vel_b=base_ang_vel_b,
            projected_gravity_b=projected_gravity_b,
            command_b=command_b,
            q_physx=q_physx,
            qd_physx=qd_physx,
        )
        if self.cfg.history_prefill == "standing_obs":
            self.history.reset(obs0)
        elif self.cfg.history_prefill == "zeros":
            self.history.reset(np.zeros_like(obs0))
        else:
            raise ValueError(f"Unsupported history_prefill: {self.cfg.history_prefill!r}")
        return obs0

    def compute_action(
        self,
        *,
        base_pos_w: Sequence[float],
        base_lin_vel_b: Sequence[float],
        base_ang_vel_b: Sequence[float],
        projected_gravity_b: Sequence[float],
        command_b: Sequence[float],
        q_physx: Sequence[float],
        qd_physx: Sequence[float],
    ) -> np.ndarray:
        """Insert current observation, run policy inference, return ``target_q_physx``."""
        import torch

        if self.model is None:
            raise RuntimeError("Policy model not loaded; call load_model() first.")

        obs_t = self.build_single_obs(
            base_pos_w=base_pos_w,
            base_lin_vel_b=base_lin_vel_b,
            base_ang_vel_b=base_ang_vel_b,
            projected_gravity_b=projected_gravity_b,
            command_b=command_b,
            q_physx=q_physx,
            qd_physx=qd_physx,
        )
        self.history.insert(obs_t)
        obs_in = self.history.get_flat()

        tensor_in = torch.from_numpy(obs_in).unsqueeze(0).to(self.device)
        with torch.no_grad():
            raw_out = self.model(tensor_in)
        act_pol = raw_out.detach().cpu().numpy().reshape(12).astype(np.float64)
        if self.clip_actions_lower_policy is not None and self.clip_actions_upper_policy is not None:
            act_pol = np.clip(act_pol, self.clip_actions_lower_policy, self.clip_actions_upper_policy)
        self.last_action_policy = act_pol

        target_q_pol = self.default_dof_pos_policy + act_pol * self.action_scale_policy
        self.target_q_physx = target_q_pol[self.physx_to_policy]
        return self.target_q_physx.copy()

    def compute_torque(self, q_physx: Sequence[float], qd_physx: Sequence[float]) -> np.ndarray:
        """Compute explicit PhysX-order joint efforts for the current physics substep."""
        if self.cfg.actuator_mode == "dcmotor":
            return dcmotor_torque_numpy(
                q_physx,
                qd_physx,
                self.target_q_physx,
                kp=self.kp_physx,
                kd=self.kd_physx,
                effort_limit=self.effort_limit_physx,
                velocity_limit=self.velocity_limit_physx,
                saturation_effort=self.saturation_effort_physx,
            )
        if self.cfg.actuator_mode == "pd_clamp":
            return explicit_pd_torque_numpy(
                q_physx,
                qd_physx,
                self.target_q_physx,
                kp=self.kp_physx,
                kd=self.kd_physx,
                torque_limit=self.effort_limit_physx,
            )
        raise ValueError(f"Unsupported actuator_mode: {self.cfg.actuator_mode!r}")
