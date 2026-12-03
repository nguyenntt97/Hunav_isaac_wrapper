"""Unitree Go2 physics robot backend for Isaac Sim 6.2.

Wraps the flat-terrain locomotion checkpoint in ``src/config/policies/go2/``
using the Isaac Sim 6.2 ``isaacsim.robot.policy.examples`` runtime API
(``PolicyArtifact``, ``PolicySpec``, ``PolicyBinding``, ``RobotPolicyRunner``)
against ``Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd``.

Key guarantees:
  - Copies ``policy.pt`` and ``env.yaml`` at run time into a caller-owned
    runtime directory (never moves or edits source files under ``src/``).
  - Binds the exact 48-dim observation and 12-dim ``JointPositionAction``
    contract from ``env.yaml`` in PhysX articulation joint order
    (``preserve_order: false``), without relying on an external IO descriptor.
  - Verifies explicit ``DCMotor`` actuation (``kp=25.0, kd=0.5,
    effort_limit=23.5, saturation_effort=23.5, velocity_limit=30.0``) via
    Isaac Sim 6.2 ``ArticulationActuators`` (``DrivePD`` + ``ClampingDCMotor``)
    and includes a direct per-physics-step PD + four-quadrant torque-speed
    clamp fallback (re-implemented after
    ``src/hunav_isaac_wrapper/robots/drivers.py`` ``_apply_explicit_torque``)
    if native explicit actuators are unavailable.
  - Exposes a clean ``RobotBackend`` interface (``spawn``, ``reset``,
    ``set_command``, ``step``, ``state``, ``close``) plus optional mounted
    pinhole camera configuration.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import tempfile
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: PhysX articulation breadth-first DOF order of Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd.
GO2_PHYSX_JOINT_NAMES: Tuple[str, ...] = (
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

DEFAULT_GO2_USD_REL_PATH: str = "Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
DEFAULT_POLICY_SOURCE_REL_DIR: str = "src/config/policies/go2"
EXPECTED_HUNAV_POLICY_SHA256: str = (
    "78a8f5246e1f5e8122aa9be1dcb27b25603596632f1510d0a4c1a230daa760cb"
)

#: Training command ranges from src/config/policies/go2/env.yaml (m/s, m/s, rad/s).
DEFAULT_COMMAND_LIMITS: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
    (-1.0, 1.0),
    (-1.0, 1.0),
    (-1.0, 1.0),
)

#: Action scale from src/config/policies/go2/env.yaml (JointPositionAction).
GO2_ACTION_SCALE: float = 0.25


def compute_file_sha256(path: str) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_policy_artifacts(
    source_dir: str,
    runtime_dir: str,
    *,
    expected_sha256: Optional[str] = EXPECTED_HUNAV_POLICY_SHA256,
) -> Dict[str, str]:
    """Copy ``policy.pt`` and ``env.yaml`` into ``runtime_dir`` without altering source.

    Args:
        source_dir: Read-only directory containing ``policy.pt`` and ``env.yaml``.
        runtime_dir: Writable runtime directory where copies will be placed.
        expected_sha256: Optional expected SHA-256 of ``policy.pt``; raises ValueError
            on mismatch if provided.

    Returns:
        Dictionary with ``policy_path``, ``env_config_path``, ``model_sha256``,
        and ``source_dir``.
    """
    src_policy = os.path.join(source_dir, "policy.pt")
    src_env = os.path.join(source_dir, "env.yaml")
    if not os.path.isfile(src_policy):
        raise FileNotFoundError(f"Policy checkpoint not found: {src_policy}")
    if not os.path.isfile(src_env):
        raise FileNotFoundError(f"Policy env config not found: {src_env}")

    os.makedirs(runtime_dir, exist_ok=True)
    dst_policy = os.path.join(runtime_dir, "policy.pt")
    dst_env = os.path.join(runtime_dir, "env.yaml")
    shutil.copy2(src_policy, dst_policy)
    shutil.copy2(src_env, dst_env)

    sha = compute_file_sha256(dst_policy)
    if expected_sha256 is not None and sha.lower() != expected_sha256.lower():
        raise ValueError(
            f"Policy SHA-256 mismatch for {dst_policy}: got {sha}, expected {expected_sha256}"
        )

    return {
        "source_dir": os.path.abspath(source_dir),
        "runtime_dir": os.path.abspath(runtime_dir),
        "policy_path": os.path.abspath(dst_policy),
        "env_config_path": os.path.abspath(dst_env),
        "model_sha256": sha,
    }


def clamp_velocity_command(
    vx: float,
    vy: float,
    wz: float,
    limits: Sequence[Tuple[float, float]] = DEFAULT_COMMAND_LIMITS,
) -> Tuple[float, float, float]:
    """Clamp body-frame velocity command ``(vx, vy, wz)`` to configured bounds."""
    return (
        max(float(limits[0][0]), min(float(limits[0][1]), float(vx))),
        max(float(limits[1][0]), min(float(limits[1][1]), float(vy))),
        max(float(limits[2][0]), min(float(limits[2][1]), float(wz))),
    )


def yaw_to_quat_wxyz(yaw_rad: float) -> Tuple[float, float, float, float]:
    """Convert planar heading yaw [rad] around +Z to a unit quaternion ``(w, x, y, z)``."""
    half = 0.5 * float(yaw_rad)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def quat_wxyz_to_rotmat(q_wxyz: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion ``[w, x, y, z]`` to a 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q_wxyz]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def world_vec_to_body(vec_world: Sequence[float], base_quat_wxyz: Sequence[float]) -> np.ndarray:
    """Rotate a 3D world-frame vector into the robot body frame."""
    return quat_wxyz_to_rotmat(base_quat_wxyz).T @ np.asarray(vec_world, dtype=np.float64)


def body_rpy_deg(base_quat_wxyz: Sequence[float]) -> Tuple[float, float, float]:
    """Return ``(roll_deg, pitch_up_deg, yaw_deg)`` in right-handed Z-up convention."""
    R = quat_wxyz_to_rotmat(base_quat_wxyz)
    pitch_up = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    return (math.degrees(roll), math.degrees(pitch_up), math.degrees(yaw))


def camera_mount_rotmat_usd(pitch_up_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Return 3x3 rotation matrix ``R_b_usd`` for a USD camera mounted on the Go2 base.

    Body frame: +X forward, +Y left, +Z up.
    USD camera frame: +X right, +Y up, -Z optical forward.
    """
    a = math.radians(float(pitch_up_deg))
    x_usd = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_usd = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float64)
    z_usd = np.array([-math.cos(a), 0.0, -math.sin(a)], dtype=np.float64)
    R = np.column_stack([x_usd, y_usd, z_usd])
    if abs(roll_deg) > 1e-12:
        r = math.radians(float(roll_deg))
        cr, sr = math.cos(-r), math.sin(-r)
        R_roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = R @ R_roll
    return R


def usd_to_opencv_rotmat(R_w_usd: np.ndarray) -> np.ndarray:
    """Convert USD camera orientation ``R_w_usd`` to OpenCV optical frame ``R_w_cv``."""
    return np.asarray(R_w_usd, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0])


def camera_world_pitch_roll_deg(R_w_usd: np.ndarray) -> Tuple[float, float]:
    """Return ``(pitch_up_deg, roll_deg)`` of a USD camera in right-handed Z-up world."""
    R_w_cv = usd_to_opencv_rotmat(R_w_usd)
    x_cv = R_w_cv[:, 0]
    y_cv = R_w_cv[:, 1]
    z_cv = R_w_cv[:, 2]
    pitch_up = math.degrees(math.asin(max(-1.0, min(1.0, float(z_cv[2])))))
    roll = math.degrees(math.atan2(float(-x_cv[2]), float(-y_cv[2])))
    return pitch_up, roll


def pinhole_usd_camera_params(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    horizontal_aperture_mm: float = 20.955,
) -> Dict[str, float]:
    """Convert pinhole intrinsics ``(fx, fy, cx, cy)`` to USD Camera attributes [mm]."""
    ha = float(horizontal_aperture_mm)
    focal_length_mm = float(fx) * ha / float(width)
    va = ha * (float(height) / float(width)) * (float(fx) / float(fy))
    h_offset_mm = -(float(cx) - float(width) * 0.5) * ha / float(width)
    v_offset_mm = (float(cy) - float(height) * 0.5) * va / float(height)
    return {
        "focal_length_mm": focal_length_mm,
        "horizontal_aperture_mm": ha,
        "vertical_aperture_mm": va,
        "horizontal_aperture_offset_mm": h_offset_mm,
        "vertical_aperture_offset_mm": v_offset_mm,
    }


def dcmotor_torque_numpy(
    q: Sequence[float],
    qd: Sequence[float],
    target_q: Sequence[float],
    kp: float | Sequence[float] = 25.0,
    kd: float | Sequence[float] = 0.5,
    effort_limit: float | Sequence[float] = 23.5,
    velocity_limit: float | Sequence[float] = 30.0,
    saturation_effort: float | Sequence[float] = 23.5,
) -> np.ndarray:
    """Compute explicit PD + four-quadrant DC motor torque-speed clamped effort.

    Re-implemented after ``src/hunav_isaac_wrapper/robots/drivers.py``
    (``_apply_explicit_torque``) and Isaac Lab's ``DCMotor._clip_effort``.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    qd_arr = np.asarray(qd, dtype=np.float64)
    tgt_arr = np.asarray(target_q, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    elim = np.asarray(effort_limit, dtype=np.float64)
    vlim = np.asarray(velocity_limit, dtype=np.float64)
    sat = np.asarray(saturation_effort, dtype=np.float64)

    raw_torque = kp_arr * (tgt_arr - q_arr) - kd_arr * qd_arr
    max_effort = np.minimum(sat * (1.0 - qd_arr / vlim), elim)
    min_effort = np.maximum(sat * (-1.0 - qd_arr / vlim), -elim)
    return np.clip(raw_torque, min_effort, max_effort)


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return np.asarray(arr)


def go2_flat_terrain_binding(env_config: Any) -> Any:
    """Build the explicit 48-obs / 12-action ``PolicyBinding`` from ``env.yaml``.

    Observation order (48-dim, no scale, no clip, history length 1):
      1. ``base_lin_vel`` (3, body frame)
      2. ``base_ang_vel`` (3, body frame)
      3. ``projected_gravity`` (3, body frame)
      4. ``generated_commands`` (3, ``[vx, vy, wz]``)
      5. ``joint_pos_rel`` (12, ``q - default_q``, PhysX DOF order)
      6. ``joint_vel_rel`` (12, ``qd - default_qd``, PhysX DOF order)
      7. ``last_action`` (12)

    Action (12-dim):
      - ``joint_position`` (``JointPositionAction``), scale ``0.25`` around
        ``default_positions`` in PhysX articulation joint order.
    """
    from isaacsim.robot.policy.examples.binding import PolicyBinding, Term

    joints = GO2_PHYSX_JOINT_NAMES
    properties = env_config.joint_properties(joints)
    width = len(joints)

    return PolicyBinding(
        observation_terms=(
            Term(semantic="base_lin_vel", width=3),
            Term(semantic="base_ang_vel", width=3),
            Term(semantic="projected_gravity", width=3),
            Term(semantic="generated_commands", width=3),
            Term(
                semantic="joint_pos_rel",
                width=width,
                joint_names=joints,
                offsets=properties.default_positions,
            ),
            Term(
                semantic="joint_vel_rel",
                width=width,
                joint_names=joints,
                offsets=properties.default_velocities,
            ),
            Term(semantic="last_action", width=width),
        ),
        action_terms=(
            Term(
                semantic="joint_position",
                width=width,
                joint_names=joints,
                offsets=properties.default_positions,
                scale=GO2_ACTION_SCALE,
            ),
        ),
    )


def make_go2_policy_spec(
    policy_path: str,
    env_config_path: str,
    usd_path: str,
    model_sha256: str,
    *,
    name: str = "go2_flat_terrain_external",
    default_spawn_position: Optional[Tuple[float, float, float]] = None,
    default_spawn_orientation: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> Any:
    """Create an Isaac Sim 6.2 ``PolicySpec`` for a flat-terrain Go2 checkpoint."""
    from isaacsim.robot.policy.examples.spec import PolicyArtifact, PolicySpec

    artifact = PolicyArtifact.from_files(
        policy_path,
        env_config_path,
        descriptor_path=None,
        backend="torchscript",
        model_sha256=model_sha256,
    )
    return PolicySpec(
        name=name,
        engines={"physx": artifact},
        usd_path=usd_path,
        default_spawn_position=default_spawn_position,
        default_spawn_orientation=default_spawn_orientation,
        binding=go2_flat_terrain_binding,
    )


class ExplicitDCMotorFallback:
    """Per-physics-step explicit PD + four-quadrant DC motor effort fallback.

    Re-implemented after ``src/hunav_isaac_wrapper/robots/drivers.py``
    (``_apply_explicit_torque``). Only used if ``RobotPolicyRunner`` does not
    attach native ``ArticulationActuators`` (e.g. ``ClampingDCMotor``).
    """

    def __init__(
        self,
        articulation: Any,
        *,
        kp: Sequence[float],
        kd: Sequence[float],
        effort_limit: Sequence[float],
        velocity_limit: Sequence[float],
        saturation_effort: Sequence[float],
    ) -> None:
        self._articulation = articulation
        self._kp = np.asarray(kp, dtype=np.float32)
        self._kd = np.asarray(kd, dtype=np.float32)
        self._effort_limit = np.asarray(effort_limit, dtype=np.float32)
        self._velocity_limit = np.asarray(velocity_limit, dtype=np.float32)
        self._saturation_effort = np.asarray(saturation_effort, dtype=np.float32)
        self._enabled = False

    def prepare(self) -> None:
        """Zero PhysX implicit drive gains so explicit efforts do not fight them."""
        n = len(self._articulation.dof_names)
        zeros = [0.0] * n
        self._articulation.set_dof_gains(stiffnesses=zeros, dampings=zeros)
        self._enabled = True

    def step(self) -> None:
        """Read current DOF state and targets, compute clamped torque, write efforts."""
        if not self._enabled:
            return
        q = _to_numpy(self._articulation.get_dof_positions())[0].astype(np.float32)
        qd = _to_numpy(self._articulation.get_dof_velocities())[0].astype(np.float32)
        target_q = _to_numpy(self._articulation.get_dof_position_targets())[0].astype(np.float32)
        torque = dcmotor_torque_numpy(
            q,
            qd,
            target_q,
            kp=self._kp,
            kd=self._kd,
            effort_limit=self._effort_limit,
            velocity_limit=self._velocity_limit,
            saturation_effort=self._saturation_effort,
        ).astype(np.float32)
        self._articulation.set_dof_efforts(torque.reshape(1, -1))


def _deinstance_prim(stage: Any, root_path: str) -> int:
    """De-instance link geometry prims so per-link transforms update off-origin."""
    from pxr import Usd

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return 0
    count = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.IsInstance():
            prim.SetInstanceable(False)
            count += 1
    return count


def _find_go2_base_prim(stage: Any, root_path: str) -> str:
    from pxr import Usd, UsdPhysics

    for suffix in ("/base", "/trunk"):
        cand = stage.GetPrimAtPath(root_path + suffix)
        if cand and cand.IsValid():
            return str(cand.GetPath())
    root = stage.GetPrimAtPath(root_path)
    if root and root.IsValid():
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(prim.GetPath())
    return root_path


class Go2RobotBackend:
    """Isaac Sim 6.2 articulated Unitree Go2 backend with flat-terrain policy.

    Lifecycle:
      1. Construct ``Go2RobotBackend(...)``
      2. Call ``spawn(stage)`` pre-play (authors USD, de-instances, mounts camera)
      3. Call ``register_physics_callback()`` (or invoke ``on_physics_step(dt)`` directly)
      4. Call ``prepare_reset(x, y, yaw)`` before ``world.reset()``
      5. Call ``set_command(vx, vy, wz)`` and step the world at 200 Hz
      6. Read ``state()`` and ``actuator_diagnostics()``
      7. Call ``close()`` before shutting down ``SimulationApp``
    """

    def __init__(
        self,
        *,
        policy_source_dir: Optional[str] = None,
        runtime_dir: Optional[str] = None,
        prim_path: str = "/World/Go2",
        usd_path: Optional[str] = None,
        usd_rel_path: str = DEFAULT_GO2_USD_REL_PATH,
        spawn_pos: Sequence[float] = (0.0, 0.0, 0.45),
        spawn_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        deinstance: bool = True,
        apply_startup_materials: bool = True,
        camera_cfg: Optional[Dict[str, Any]] = None,
        command_limits: Optional[Sequence[Tuple[float, float]]] = None,
        expected_sha256: Optional[str] = EXPECTED_HUNAV_POLICY_SHA256,
        policy_name: str = "go2_flat_terrain_external",
        policy_adapter: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.policy_adapter_dict = dict(policy_adapter) if policy_adapter is not None else None
        self._adapter_cfg: Any = None
        self._adapter_ctrl: Any = None
        self._adapter_articulation: Any = None
        self._adapter_tick: int = 0
        self._adapter_dof_friction_applied: Optional[bool] = None

        if self.policy_adapter_dict is not None:
            from fb2_isaac.backends.policy_adapters import PolicyAdapterConfig, PolicyAdapterController

            self._adapter_cfg = PolicyAdapterConfig.from_dict(self.policy_adapter_dict)
            self._adapter_ctrl = PolicyAdapterController(self._adapter_cfg, device="cuda")
            self.policy_source_dir = os.path.dirname(self._adapter_cfg.model_path)
            resolved_cmd_limits = (
                command_limits if command_limits is not None else self._adapter_cfg.command_limits
            )
            policy_name = str(policy_name or self._adapter_cfg.name)
        else:
            if policy_source_dir is None:
                raise ValueError("policy_source_dir is required when policy_adapter is not set")
            self.policy_source_dir = os.path.abspath(policy_source_dir)
            resolved_cmd_limits = (
                command_limits if command_limits is not None else DEFAULT_COMMAND_LIMITS
            )

        self._owns_runtime_dir = runtime_dir is None
        self.runtime_dir = (
            os.path.abspath(runtime_dir)
            if runtime_dir is not None
            else tempfile.mkdtemp(prefix="fb2_go2_policy_")
        )
        self.prim_path = str(prim_path)
        self.usd_path = usd_path
        self.usd_rel_path = str(usd_rel_path)
        self.spawn_pos = [float(v) for v in spawn_pos]
        self.spawn_quat_wxyz = [float(v) for v in spawn_quat_wxyz]
        self.deinstance = bool(deinstance)
        self.apply_startup_materials = bool(apply_startup_materials)
        self.camera_cfg = dict(camera_cfg) if camera_cfg is not None else None
        self.command_limits = tuple((float(lo), float(hi)) for lo, hi in resolved_cmd_limits)
        self.expected_sha256 = expected_sha256
        self.policy_name = str(policy_name)

        self.artifact_info: Optional[Dict[str, str]] = None
        self.spec: Any = None
        self.runner: Any = None
        self.base_prim_path: Optional[str] = None
        self.mounted_cam_path: Optional[str] = None
        self.deinstanced_prims: int = 0
        self.startup_material_entities: List[str] = []

        self._phys_cb_id: Optional[Any] = None
        self._pre_cb_id: Optional[Any] = None
        self._fallback_actuator: Optional[ExplicitDCMotorFallback] = None
        self._actuator_mode: str = "uninitialized"
        self._dof_names_verified: Optional[List[str]] = None
        self._gains_after_init: Optional[Dict[str, List[float]]] = None

        self._ready: bool = False
        self._failed: bool = False
        self._error: Optional[str] = None
        self._cmd: List[float] = [0.0, 0.0, 0.0]
        self._target_start_pos: List[float] = list(self.spawn_pos)
        self._target_start_quat: List[float] = list(self.spawn_quat_wxyz)
        self._physics_steps: int = 0

        self._mount_local_xyz: np.ndarray = np.array([0.23, 0.0, 0.10], dtype=np.float64)
        self._R_b_usd: np.ndarray = camera_mount_rotmat_usd(9.67, 0.0)
        if self.camera_cfg is not None:
            init_z = float(self.camera_cfg.get("calibrated_mount_z_m") or (
                float(self.camera_cfg.get("target_walking_height_m", 0.43))
                - float(self.camera_cfg.get("initial_walking_base_z_m", 0.326))
            ))
            self._mount_local_xyz = np.array(
                [
                    float(self.camera_cfg.get("mount_x_m", 0.23)),
                    float(self.camera_cfg.get("mount_y_m", 0.0)),
                    init_z,
                ],
                dtype=np.float64,
            )
            self._R_b_usd = camera_mount_rotmat_usd(
                pitch_up_deg=float(self.camera_cfg.get("pitch_up_deg", 9.67)),
                roll_deg=float(self.camera_cfg.get("roll_deg", 0.0)),
            )

    @property
    def articulation(self) -> Any:
        if self._adapter_ctrl is not None:
            return self._adapter_articulation
        return self.runner.articulation if self.runner is not None else None

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def physics_dt(self) -> float:
        if self._adapter_cfg is not None:
            return float(self._adapter_cfg.physics_dt)
        return float(self.runner.physics_dt)

    @property
    def decimation(self) -> int:
        if self._adapter_cfg is not None:
            return int(self._adapter_cfg.decimation)
        return int(self.runner.decimation)

    @property
    def mount_local_xyz(self) -> np.ndarray:
        return self._mount_local_xyz.copy()

    def _spawn_with_adapter(self, stage: Any) -> Any:
        """Opt-in spawn path for external policies with custom training interfaces."""
        from isaacsim.core.experimental.prims import Articulation
        from isaacsim.robot.policy.examples.env_config import SpawnProps
        from isaacsim.robot.policy.examples.usd_props import spawn_policy_robot
        from pxr import UsdPhysics, UsdShade

        cfg = self._adapter_cfg
        spawn_props = SpawnProps(
            usd_path=self.usd_path,
            rigid_body_props={
                "disable_gravity": False,
                "linear_damping": 0.0,
                "angular_damping": 0.0,
                "max_linear_velocity": 1000.0,
                "max_angular_velocity": 1000.0,
                "max_depenetration_velocity": 1.0,
                "retain_accelerations": False,
            },
            joint_drive_props={"ensure_drives_exist": True},
            articulation_props={
                "enabled_self_collisions": bool(cfg.enabled_self_collisions),
                "solver_position_iteration_count": int(cfg.solver_position_iteration_count),
                "solver_velocity_iteration_count": int(cfg.solver_velocity_iteration_count),
            },
        )
        spawn_policy_robot(self.prim_path, self.usd_path, spawn_props, {})
        articulation = Articulation(self.prim_path)
        self._adapter_articulation = articulation

        if self.deinstance:
            self.deinstanced_prims = _deinstance_prim(stage, self.prim_path)

        if self.apply_startup_materials:
            mat_path = f"{self.prim_path}/PolicyMaterials/robot_material"
            mat = UsdShade.Material.Define(stage, mat_path)
            pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pmat.CreateStaticFrictionAttr().Set(float(cfg.robot_static_friction))
            pmat.CreateDynamicFrictionAttr().Set(float(cfg.robot_dynamic_friction))
            pmat.CreateRestitutionAttr().Set(float(cfg.robot_restitution))
            robot_prim = stage.GetPrimAtPath(self.prim_path)
            UsdShade.MaterialBindingAPI.Apply(robot_prim).Bind(
                mat,
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                materialPurpose="physics",
            )
            self.startup_material_entities = ["robot"]

        export_jit = (
            os.path.join(self.runtime_dir, f"{cfg.name}_actor_jit.pt")
            if cfg.model_format == "rsl_rl_checkpoint"
            else None
        )
        meta = self._adapter_ctrl.load_model(export_jit_path=export_jit)
        self.artifact_info = {
            "source_dir": os.path.dirname(cfg.model_path),
            "runtime_dir": self.runtime_dir,
            "policy_path": cfg.model_path,
            "env_config_path": None,
            "model_sha256": meta["model_sha256"],
            "model_format": meta["model_format"],
            "size_bytes": meta["size_bytes"],
        }
        if "layer_dims" in meta:
            self.artifact_info["layer_dims"] = meta["layer_dims"]
        if "checkpoint_iter" in meta:
            self.artifact_info["checkpoint_iter"] = meta["checkpoint_iter"]

        self.base_prim_path = _find_go2_base_prim(stage, self.prim_path)
        if self.camera_cfg is not None:
            self.mounted_cam_path = self._define_mounted_camera(
                stage, self.base_prim_path, self.camera_cfg, float(self._mount_local_xyz[2])
            )
        return articulation

    def spawn(self, stage: Any = None) -> Any:
        """Copy policy artifacts, spawn the Go2 articulation, and attach camera."""
        import omni.kit.app
        import omni.usd
        from isaacsim.storage.native import get_assets_root_path

        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        if not ext_mgr.is_extension_enabled("isaacsim.robot.policy.examples"):
            ext_mgr.set_extension_enabled_immediate("isaacsim.robot.policy.examples", True)

        if stage is None:
            stage = omni.usd.get_context().get_stage()

        if self.usd_path is None:
            assets_root = get_assets_root_path()
            if not assets_root:
                raise RuntimeError("get_assets_root_path() returned empty/None")
            self.usd_path = f"{assets_root.rstrip('/')}/{self.usd_rel_path}"

        if self._adapter_ctrl is not None:
            return self._spawn_with_adapter(stage)

        from isaacsim.robot.policy.examples.runtime import RobotPolicyRunner

        self.artifact_info = copy_policy_artifacts(
            self.policy_source_dir,
            self.runtime_dir,
            expected_sha256=self.expected_sha256,
        )

        self.spec = make_go2_policy_spec(
            policy_path=self.artifact_info["policy_path"],
            env_config_path=self.artifact_info["env_config_path"],
            usd_path=self.usd_path,
            model_sha256=self.artifact_info["model_sha256"],
            name=self.policy_name,
            default_spawn_position=tuple(self.spawn_pos),
            default_spawn_orientation=tuple(self.spawn_quat_wxyz),
        )
        self.runner = RobotPolicyRunner(
            self.spec,
            prim_path=self.prim_path,
            position=self.spawn_pos,
            orientation=self.spawn_quat_wxyz,
        )
        articulation = self.runner.spawn()

        if self.deinstance:
            self.deinstanced_prims = _deinstance_prim(stage, self.prim_path)

        if self.apply_startup_materials:
            applied = self.runner.apply_scene_properties()
            self.startup_material_entities = sorted(str(x) for x in applied)

        self.base_prim_path = _find_go2_base_prim(stage, self.prim_path)
        if self.camera_cfg is not None:
            self.mounted_cam_path = self._define_mounted_camera(
                stage, self.base_prim_path, self.camera_cfg, float(self._mount_local_xyz[2])
            )

        return articulation

    def _define_mounted_camera(
        self,
        stage: Any,
        base_prim_path: str,
        cam_cfg: Dict[str, Any],
        local_z_m: float,
    ) -> str:
        from pxr import Gf, UsdGeom

        cam_path = f"{base_prim_path}/D435i"
        cam = UsdGeom.Camera.Define(stage, cam_path)
        params = pinhole_usd_camera_params(
            width=int(cam_cfg["width"]),
            height=int(cam_cfg["height"]),
            fx=float(cam_cfg["fx"]),
            fy=float(cam_cfg["fy"]),
            cx=float(cam_cfg["cx"]),
            cy=float(cam_cfg["cy"]),
            horizontal_aperture_mm=float(cam_cfg.get("horizontal_aperture_mm", 20.955)),
        )
        cam.CreateFocalLengthAttr().Set(params["focal_length_mm"])
        cam.CreateHorizontalApertureAttr().Set(params["horizontal_aperture_mm"])
        cam.CreateVerticalApertureAttr().Set(params["vertical_aperture_mm"])
        cam.CreateHorizontalApertureOffsetAttr().Set(params["horizontal_aperture_offset_mm"])
        cam.CreateVerticalApertureOffsetAttr().Set(params["vertical_aperture_offset_mm"])
        clip = cam_cfg.get("clipping_range", [0.05, 100.0])
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(float(clip[0]), float(clip[1])))
        self.set_camera_mount_z(local_z_m, stage=stage, cam_path=cam_path)
        return cam_path

    def set_camera_mount_z(
        self,
        local_z_m: float,
        *,
        stage: Any = None,
        cam_path: Optional[str] = None,
    ) -> None:
        """Update the mounted camera local Z offset on the Go2 base link."""
        import omni.usd
        from pxr import Gf, UsdGeom

        if stage is None:
            stage = omni.usd.get_context().get_stage()
        target_cam_path = cam_path or self.mounted_cam_path
        self._mount_local_xyz[2] = float(local_z_m)

        if target_cam_path is None:
            return

        R = self._R_b_usd
        m = Gf.Matrix4d(
            float(R[0, 0]), float(R[1, 0]), float(R[2, 0]), 0.0,
            float(R[0, 1]), float(R[1, 1]), float(R[2, 1]), 0.0,
            float(R[0, 2]), float(R[1, 2]), float(R[2, 2]), 0.0,
            float(self._mount_local_xyz[0]),
            float(self._mount_local_xyz[1]),
            float(self._mount_local_xyz[2]),
            1.0,
        )
        prim = stage.GetPrimAtPath(target_cam_path)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(m)

    def register_physics_callback(self) -> None:
        """Register the runner callback on ``IsaacEvents.POST_PHYSICS_STEP``."""
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager

        if self._phys_cb_id is None:
            self._phys_cb_id = SimulationManager.register_callback(
                self.on_physics_step, IsaacEvents.POST_PHYSICS_STEP
            )

    def deregister_physics_callback(self) -> None:
        from isaacsim.core.simulation_manager import SimulationManager

        if self._phys_cb_id is not None:
            SimulationManager.deregister_callback(self._phys_cb_id)
            self._phys_cb_id = None
        if self._pre_cb_id is not None:
            SimulationManager.deregister_callback(self._pre_cb_id)
            self._pre_cb_id = None

    def prepare_reset(
        self,
        *,
        start_pos: Optional[Sequence[float]] = None,
        start_quat_wxyz: Optional[Sequence[float]] = None,
    ) -> None:
        """Schedule a clean robot and policy reset on the next physics tick."""
        self._ready = False
        self._cmd = [0.0, 0.0, 0.0]
        self._target_start_pos = (
            [float(v) for v in start_pos] if start_pos is not None else list(self.spawn_pos)
        )
        self._target_start_quat = (
            [float(v) for v in start_quat_wxyz]
            if start_quat_wxyz is not None
            else list(self.spawn_quat_wxyz)
        )

    def reset(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, z: Optional[float] = None) -> None:
        """Prepare a reset at planar pose ``(x, y, yaw)`` (called before ``world.reset()``)."""
        z_val = self.spawn_pos[2] if z is None else float(z)
        self.prepare_reset(
            start_pos=[float(x), float(y), z_val],
            start_quat_wxyz=yaw_to_quat_wxyz(yaw),
        )

    def set_command(self, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        """Set body-frame velocity command ``[vx, vy, wz]`` clamped to policy bounds."""
        clamped = clamp_velocity_command(vx, vy, wz, self.command_limits)
        self._cmd = [clamped[0], clamped[1], clamped[2]]
        return clamped

    def step(self, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        """Update the body-frame velocity command (consumed on physics ticks)."""
        return self.set_command(vx, vy, wz)

    def _verify_runtime_and_actuators(self) -> None:
        """Verify DOF ordering and explicit DCMotor actuation after runtime init."""
        art = self.runner.articulation
        dof_names = tuple(str(n) for n in art.dof_names)
        if dof_names != GO2_PHYSX_JOINT_NAMES:
            raise RuntimeError(
                f"Go2 articulation DOF order mismatch: got {dof_names}, "
                f"expected {GO2_PHYSX_JOINT_NAMES}"
            )
        self._dof_names_verified = list(dof_names)

        actuators = getattr(self.runner, "_actuators", None)
        if actuators is not None and len(actuators.actuators) > 0:
            self._actuator_mode = "native_articulation_actuators_dcmotor"
        else:
            # Fallback: explicit per-physics-step PD + 4-quadrant DCMotor torque clamp
            # re-implemented after src/hunav_isaac_wrapper/robots/drivers.py.
            from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

            specs = self.runner.env_config.actuator_model_specs(dof_names)
            if specs:
                s0 = specs[0]
                kp, kd = s0.stiffness, s0.damping
                elim, vlim, sat = s0.effort_limit, s0.velocity_limit, s0.saturation_effort
            else:
                jp = self.runner.env_config.joint_properties(dof_names)
                kp, kd = jp.stiffness, jp.damping
                elim = [23.5] * len(dof_names)
                vlim = [30.0] * len(dof_names)
                sat = [23.5] * len(dof_names)

            self._fallback_actuator = ExplicitDCMotorFallback(
                art,
                kp=kp,
                kd=kd,
                effort_limit=elim,
                velocity_limit=vlim,
                saturation_effort=sat,
            )
            self._fallback_actuator.prepare()
            if self._pre_cb_id is None:
                self._pre_cb_id = SimulationManager.register_callback(
                    lambda _dt, _ctx=None: self._fallback_actuator.step(),
                    event=SimulationEvent.PHYSICS_PRE_STEP,
                )
            self._actuator_mode = "explicit_dcmotor_fallback"

        try:
            stiff, damp = art.get_dof_gains()
            self._gains_after_init = {
                "stiffness": [float(v) for v in _to_numpy(stiff).reshape(-1)],
                "damping": [float(v) for v in _to_numpy(damp).reshape(-1)],
            }
        except Exception:
            self._gains_after_init = None

    def _read_adapter_obs_inputs(self) -> Dict[str, Any]:
        art = self._adapter_articulation
        pos_w, quat_w = art.get_world_poses()
        lin_w, ang_w = art.get_velocities()
        base_pos = _to_numpy(pos_w)[0].astype(np.float64)
        base_quat = _to_numpy(quat_w)[0].astype(np.float64)
        vel_body = world_vec_to_body(_to_numpy(lin_w)[0].astype(np.float64), base_quat)
        ang_body = world_vec_to_body(_to_numpy(ang_w)[0].astype(np.float64), base_quat)
        proj_grav = world_vec_to_body(np.array([0.0, 0.0, -1.0], dtype=np.float64), base_quat)
        q_physx = _to_numpy(art.get_dof_positions())[0].astype(np.float64)
        qd_physx = _to_numpy(art.get_dof_velocities())[0].astype(np.float64)
        return {
            "base_pos_w": base_pos,
            "base_lin_vel_b": vel_body,
            "base_ang_vel_b": ang_body,
            "projected_gravity_b": proj_grav,
            "q_physx": q_physx,
            "qd_physx": qd_physx,
        }

    def _apply_adapter_torque(self, _dt: float = 0.0, _ctx: Any = None) -> None:
        if (
            self._failed
            or not self._ready
            or self._adapter_ctrl is None
            or self._adapter_articulation is None
        ):
            return
        art = self._adapter_articulation
        if not art.is_physics_tensor_entity_valid():
            return
        q_physx = _to_numpy(art.get_dof_positions())[0].astype(np.float64)
        qd_physx = _to_numpy(art.get_dof_velocities())[0].astype(np.float64)
        tau = self._adapter_ctrl.compute_torque(q_physx, qd_physx).astype(np.float32)
        art.set_dof_efforts(tau.reshape(1, -1))

    def _initialize_adapter_runtime(self) -> None:
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
        from omni.physics.core import get_physics_simulation_interface

        art = self._adapter_articulation
        cfg = self._adapter_cfg
        ctrl = self._adapter_ctrl

        dof_names = tuple(str(n) for n in art.dof_names)
        if dof_names != GO2_PHYSX_JOINT_NAMES:
            raise RuntimeError(
                f"Go2 articulation DOF order mismatch: got {dof_names}, "
                f"expected {GO2_PHYSX_JOINT_NAMES}"
            )
        self._dof_names_verified = list(dof_names)

        art.set_dof_drive_types("force")
        get_physics_simulation_interface().flush_changes()
        art.switch_dof_control_mode("effort")

        n = len(dof_names)
        art.set_dof_armatures([float(cfg.armature)] * n)
        try:
            art.set_dof_friction_properties(
                static_frictions=[float(cfg.joint_friction)] * n,
                dynamic_frictions=[float(cfg.joint_friction)] * n,
                viscous_frictions=[0.0] * n,
            )
            self._adapter_dof_friction_applied = True
        except Exception:
            self._adapter_dof_friction_applied = False

        art.set_dof_gains(stiffnesses=[0.0] * n, dampings=[0.0] * n)
        art.set_dof_max_efforts([float(v) for v in ctrl.effort_limit_physx])
        get_physics_simulation_interface().flush_changes()
        art.set_dof_max_velocities([float(v) for v in ctrl.velocity_limit_physx])

        default_q_list = [float(v) for v in ctrl.default_dof_pos_physx]
        art.set_default_state(
            positions=[list(self._target_start_pos)],
            orientations=[list(self._target_start_quat)],
            linear_velocities=[[0.0, 0.0, 0.0]],
            angular_velocities=[[0.0, 0.0, 0.0]],
            dof_positions=[default_q_list],
            dof_velocities=[[0.0] * n],
        )
        art.reset_to_default_state()

        sim_view = SimulationManager.get_physics_simulation_view()
        if sim_view is not None:
            try:
                sim_view.update_articulations_kinematic()
            except Exception:
                pass

        obs_inputs = self._read_adapter_obs_inputs()
        ctrl.reset(command_b=self._cmd, **obs_inputs)
        ctrl.compute_action(command_b=self._cmd, **obs_inputs)
        self._adapter_tick = 1
        self._actuator_mode = f"adapter_explicit_{cfg.actuator_mode}"

        if self._pre_cb_id is None:
            self._pre_cb_id = SimulationManager.register_callback(
                self._apply_adapter_torque,
                event=SimulationEvent.PHYSICS_PRE_STEP,
            )

        try:
            stiff, damp = art.get_dof_gains()
            self._gains_after_init = {
                "stiffness": [float(v) for v in _to_numpy(stiff).reshape(-1)],
                "damping": [float(v) for v in _to_numpy(damp).reshape(-1)],
            }
        except Exception:
            self._gains_after_init = None

    def _on_physics_step_adapter(self, dt: float) -> None:
        del dt
        art = self._adapter_articulation
        if self._failed or art is None:
            return
        if not art.is_physics_tensor_entity_valid():
            self._ready = False
        try:
            if not self._ready:
                self._initialize_adapter_runtime()
                self._ready = True
            else:
                if self._adapter_tick % self._adapter_cfg.decimation == 0:
                    obs_inputs = self._read_adapter_obs_inputs()
                    self._adapter_ctrl.compute_action(command_b=self._cmd, **obs_inputs)
                self._adapter_tick += 1
            self._physics_steps += 1
        except Exception as exc:
            self._failed = True
            self._error = traceback.format_exc()
            print(f"[robot_go2] ERROR in adapter physics callback: {exc}", flush=True)

    def on_physics_step(self, dt: float, _context: Any = None) -> None:
        """Advance the Go2 locomotion policy by one physics step."""
        if self._adapter_ctrl is not None:
            self._on_physics_step_adapter(dt)
            return
        if self._failed or self.runner is None or self.runner.articulation is None:
            return
        if not self.runner.articulation.is_physics_tensor_entity_valid():
            self._ready = False
        try:
            if self._ready:
                self.runner.step(dt, self._cmd)
            else:
                first_build = self.runner._controller is None
                if first_build:
                    self.runner.restart_from_default_state(self._cmd)
                    self._verify_runtime_and_actuators()
                if (
                    self._target_start_pos != self.spawn_pos
                    or self._target_start_quat != self.spawn_quat_wxyz
                    or self._physics_steps > 0
                ):
                    self.runner.articulation.set_default_state(
                        positions=[list(self._target_start_pos)],
                        orientations=[list(self._target_start_quat)],
                    )
                    self.runner.restart_from_default_state(self._cmd)
                    if self._fallback_actuator is not None:
                        self._fallback_actuator.prepare()
                self._ready = True
            self._physics_steps += 1
        except Exception as exc:
            self._failed = True
            self._error = traceback.format_exc()
            print(f"[robot_go2] ERROR in physics callback: {exc}", flush=True)

    def state(self) -> Dict[str, Any]:
        """Read current robot base pose, velocities, and mounted camera world pose."""
        art = self.articulation
        pos_w, quat_w = art.get_world_poses()
        lin_w, ang_w = art.get_velocities()
        base_pos = _to_numpy(pos_w)[0].astype(np.float64)
        base_quat = _to_numpy(quat_w)[0].astype(np.float64)
        vel_world = _to_numpy(lin_w)[0].astype(np.float64)
        ang_world = _to_numpy(ang_w)[0].astype(np.float64)
        vel_body = world_vec_to_body(vel_world, base_quat)
        ang_body = world_vec_to_body(ang_world, base_quat)
        rpy = body_rpy_deg(base_quat)

        R_w_b = quat_wxyz_to_rotmat(base_quat)
        cam_pos = base_pos + R_w_b @ self._mount_local_xyz
        R_w_usd = R_w_b @ self._R_b_usd
        R_w_cv = usd_to_opencv_rotmat(R_w_usd)
        cam_pitch, cam_roll = camera_world_pitch_roll_deg(R_w_usd)

        return {
            "base_pos": base_pos,
            "base_quat_wxyz": base_quat,
            "base_rpy_deg": rpy,
            "vel_world": vel_world,
            "ang_vel_world": ang_world,
            "vel_body": vel_body,
            "ang_vel_body": ang_body,
            "cam_pos": cam_pos,
            "cam_R_w_usd": R_w_usd,
            "cam_R_w_cv": R_w_cv,
            "cam_pitch_up_deg": float(cam_pitch),
            "cam_roll_deg": float(cam_roll),
        }

    def joint_state(self) -> Dict[str, Any]:
        """Read current 12-DOF joint positions [rad] and velocities [rad/s] in PhysX DOF order."""
        art = self.articulation
        q = _to_numpy(art.get_dof_positions())[0].astype(np.float64)
        qd = _to_numpy(art.get_dof_velocities())[0].astype(np.float64)
        return {
            "joint_names": list(GO2_PHYSX_JOINT_NAMES),
            "joint_pos_rad": q,
            "joint_vel_radps": qd,
        }

    def actuator_diagnostics(self) -> Dict[str, Any]:
        """Return verified runtime metadata for policy and explicit DCMotor actuation."""
        if self._adapter_ctrl is not None:
            cfg = self._adapter_cfg
            ctrl = self._adapter_ctrl
            return {
                "policy_runner_class": "fb2_isaac.backends.policy_adapters.PolicyAdapterController",
                "policy_spec_name": self.policy_name,
                "usd_path": self.usd_path,
                "artifact": dict(self.artifact_info) if self.artifact_info is not None else None,
                "engine": "physx",
                "physics_dt": self.physics_dt,
                "decimation": self.decimation,
                "action_scale": [float(v) for v in ctrl.action_scale_policy],
                "policy_joint_names": list(cfg.policy_joint_names),
                "policy_to_physx_indices": [int(v) for v in ctrl.policy_to_physx],
                "single_obs_dim": int(ctrl.single_obs_dim),
                "history_length": int(cfg.history_length),
                "history_order": cfg.history_order,
                "history_prefill": cfg.history_prefill,
                "total_obs_dim": int(ctrl.total_obs_dim),
                "dof_names_verified": self._dof_names_verified,
                "actuator_mode": self._actuator_mode,
                "native_actuators_present": False,
                "native_actuated_dof_indices": None,
                "native_actuator_count": 0,
                "env_actuator_specs": [
                    {
                        "class_name": cfg.actuator_mode,
                        "n_joints": 12,
                        "stiffness_physx": [float(v) for v in ctrl.kp_physx],
                        "damping_physx": [float(v) for v in ctrl.kd_physx],
                        "effort_limit_physx": [float(v) for v in ctrl.effort_limit_physx],
                        "velocity_limit_physx": [float(v) for v in ctrl.velocity_limit_physx],
                        "saturation_effort_physx": [float(v) for v in ctrl.saturation_effort_physx],
                        "armature": float(cfg.armature),
                        "joint_friction": float(cfg.joint_friction),
                        "dof_friction_applied": self._adapter_dof_friction_applied,
                    }
                ],
                "physx_implicit_gains_after_init": self._gains_after_init,
                "deinstanced_prims": self.deinstanced_prims,
                "startup_material_entities": list(self.startup_material_entities),
            }
        actuators = getattr(self.runner, "_actuators", None) if self.runner is not None else None
        specs = (
            self.runner.env_config.actuator_model_specs(GO2_PHYSX_JOINT_NAMES)
            if self.runner is not None
            else []
        )
        return {
            "policy_runner_class": (
                f"{type(self.runner).__module__}.{type(self.runner).__qualname__}"
                if self.runner is not None
                else None
            ),
            "policy_spec_name": self.policy_name,
            "usd_path": self.usd_path,
            "artifact": dict(self.artifact_info) if self.artifact_info is not None else None,
            "engine": self.runner.engine if self.runner is not None else None,
            "physics_dt": self.physics_dt if self.runner is not None else None,
            "decimation": self.decimation if self.runner is not None else None,
            "action_scale": GO2_ACTION_SCALE,
            "dof_names_verified": self._dof_names_verified,
            "actuator_mode": self._actuator_mode,
            "native_actuators_present": actuators is not None,
            "native_actuated_dof_indices": (
                list(actuators.actuated_dof_indices) if actuators is not None else None
            ),
            "native_actuator_count": len(actuators.actuators) if actuators is not None else 0,
            "env_actuator_specs": [
                {
                    "class_name": s.class_name,
                    "n_joints": len(s.joints),
                    "stiffness": float(s.stiffness[0]) if s.stiffness else None,
                    "damping": float(s.damping[0]) if s.damping else None,
                    "effort_limit": float(s.effort_limit[0]) if s.effort_limit else None,
                    "velocity_limit": float(s.velocity_limit[0]) if s.velocity_limit else None,
                    "saturation_effort": float(s.saturation_effort[0]) if s.saturation_effort else None,
                }
                for s in specs
            ],
            "physx_implicit_gains_after_init": self._gains_after_init,
            "deinstanced_prims": self.deinstanced_prims,
            "startup_material_entities": list(self.startup_material_entities),
        }

    def close(self) -> None:
        """Release callbacks, policy runner, and temporary runtime copies."""
        try:
            self.deregister_physics_callback()
        except Exception:
            pass
        if self.runner is not None:
            try:
                self.runner.close()
            except Exception:
                pass
            self.runner = None
        if self._owns_runtime_dir and os.path.isdir(self.runtime_dir):
            try:
                shutil.rmtree(self.runtime_dir, ignore_errors=True)
            except Exception:
                pass
