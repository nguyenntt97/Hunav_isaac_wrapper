"""Pure-Python math, cadence, contact-filtering, and metric utilities for Step 0 P8.

Kept free of Isaac Sim imports so every geometric transform, cadence schedule,
and metric formula can be unit-tested on any CPU machine.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def build_render_schedule(
    physics_hz: int,
    cadence: Sequence[int],
    duration_s: float,
) -> List[Dict[str, Any]]:
    """Build exact physics-step counts and true render timestamps for a trial.

    Example:
        physics_hz=200, cadence=[7, 7, 6] yields frames at
        t = 0.035, 0.070, 0.100, 0.135, 0.170, 0.200 s ... (30.000 Hz average).
    """
    if physics_hz <= 0:
        raise ValueError(f"physics_hz must be positive, got {physics_hz}")
    cadence_list = [int(c) for c in cadence]
    if not cadence_list or any(c <= 0 for c in cadence_list):
        raise ValueError(f"cadence must contain positive integers, got {cadence}")

    dt = 1.0 / float(physics_hz)
    target_steps = int(round(duration_s * physics_hz))
    schedule: List[Dict[str, Any]] = []
    step_total = 0
    frame_idx = 0
    while step_total < target_steps:
        substeps = cadence_list[frame_idx % len(cadence_list)]
        step_total += substeps
        schedule.append(
            {
                "frame_idx": frame_idx,
                "substeps": substeps,
                "physics_step": step_total,
                "render_time_s": round(step_total * dt, 9),
            }
        )
        frame_idx += 1
    return schedule


def quat_wxyz_to_rotmat(q_wxyz: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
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


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(np.linalg.norm(q), 1e-12)
    return q


def world_vec_to_body(vec_world: Sequence[float], base_quat_wxyz: Sequence[float]) -> np.ndarray:
    """Rotate a 3D vector from world frame into the robot body frame."""
    R_w_b = quat_wxyz_to_rotmat(base_quat_wxyz)
    return R_w_b.T @ np.asarray(vec_world, dtype=np.float64)


def body_rpy_deg(base_quat_wxyz: Sequence[float]) -> Tuple[float, float, float]:
    """Return (roll_deg, pitch_up_deg, yaw_deg) of a right-handed Z-up body.

    Convention:
      +X forward, +Y left, +Z up.
      roll_deg > 0: right side down (rotation around +X).
      pitch_up_deg > 0: nose pitched UP (body +X has positive world Z).
      yaw_deg > 0: counter-clockwise around +Z.
    """
    R = quat_wxyz_to_rotmat(base_quat_wxyz)
    pitch_up = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    return (math.degrees(roll), math.degrees(pitch_up), math.degrees(yaw))


def camera_mount_rotmat_usd(pitch_up_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Return 3x3 rotation matrix R_b_usd for a USD camera mounted on the robot base.

    Body frame: +X forward, +Y left, +Z up.
    USD camera frame: +X right, +Y up, -Z optical forward.
    When roll_deg == 0 and pitch_up_deg > 0, optical axis points along
    [cos(pitch), 0, +sin(pitch)] in the robot body frame.
    """
    a = math.radians(float(pitch_up_deg))
    # Columns of R_b_usd: [x_usd, y_usd, z_usd] expressed in body frame
    x_usd = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_usd = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float64)
    z_usd = np.array([-math.cos(a), 0.0, -math.sin(a)], dtype=np.float64)
    R = np.column_stack([x_usd, y_usd, z_usd])
    if abs(roll_deg) > 1e-12:
        # Roll clockwise around optical axis (+z_cv = -z_usd) -> rotation by -roll around +z_usd
        r = math.radians(float(roll_deg))
        cr, sr = math.cos(-r), math.sin(-r)
        R_roll = np.array(
            [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        R = R @ R_roll
    return R


def camera_world_pitch_roll_deg(R_w_usd: np.ndarray) -> Tuple[float, float]:
    """Return (pitch_up_deg, roll_deg) of a USD camera in right-handed Z-up world frame.

    Converts USD camera frame to OpenCV optical frame:
      R_w_cv = R_w_usd @ diag(1, -1, -1)
    where x_cv = right, y_cv = down, z_cv = optical forward.
    - pitch_up_deg > 0 when optical axis points above the horizontal plane.
    - roll_deg = atan2(-x_cv[2], -y_cv[2]), 0 when image right is horizontal and up is +Z.
    """
    R_w_cv = np.asarray(R_w_usd, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0])
    x_cv = R_w_cv[:, 0]
    y_cv = R_w_cv[:, 1]
    z_cv = R_w_cv[:, 2]
    pitch_up = math.degrees(math.asin(max(-1.0, min(1.0, float(z_cv[2])))))
    roll = math.degrees(math.atan2(float(-x_cv[2]), float(-y_cv[2])))
    return pitch_up, roll


def d435i_usd_camera_params(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    horizontal_aperture_mm: float = 20.955,
) -> Dict[str, float]:
    """Convert pinhole intrinsics (fx, fy, cx, cy) to USD Camera attributes [mm]."""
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


def classify_contact_pair(
    prim0: str,
    prim1: str,
    robot_prefix: str = "/World/Go2",
    floor_prefix: str = "/World/Floor",
    wall_prefix: str = "/World/Wall",
) -> str:
    """Classify a PhysX contact pair for robot obstacle and fall monitoring.

    Returns one of:
      - "go2_wall": any Go2 link touching the wall
      - "body_floor": Go2 base/trunk/head touching the floor (fall indicator)
      - "foot_floor": Go2 non-body link (foot/calf/thigh/hip) touching the floor
      - "self": Go2-to-Go2 contact
      - "other": anything else
    """
    p0 = str(prim0)
    p1 = str(prim1)
    r0 = p0 == robot_prefix or p0.startswith(robot_prefix + "/")
    r1 = p1 == robot_prefix or p1.startswith(robot_prefix + "/")
    f0 = p0 == floor_prefix or p0.startswith(floor_prefix + "/")
    f1 = p1 == floor_prefix or p1.startswith(floor_prefix + "/")
    w0 = p0 == wall_prefix or p0.startswith(wall_prefix + "/")
    w1 = p1 == wall_prefix or p1.startswith(wall_prefix + "/")

    if r0 and r1:
        return "self"
    if (r0 and w1) or (r1 and w0):
        return "go2_wall"
    if (r0 and f1) or (r1 and f0):
        robot_prim = p0 if r0 else p1
        rel = robot_prim[len(robot_prefix):].lower()
        body_tokens = ("/base", "/trunk", "/head")
        if any(tok in rel for tok in body_tokens) and "foot" not in rel and "calf" not in rel:
            return "body_floor"
        return "foot_floor"
    return "other"


def _stats(values: np.ndarray) -> Dict[str, Optional[float]]:
    if values.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "ptp": None}
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": vmin,
        "max": vmax,
        "ptp": vmax - vmin,
    }


def compute_steady_metrics(
    samples: List[Dict[str, Any]],
    cmd: Sequence[float],
    steady_after_s: float,
    steady_end_s: Optional[float] = None,
    min_base_z_m: float = 0.16,
    max_tilt_deg: float = 60.0,
) -> Dict[str, Any]:
    """Compute steady-state velocity, height, camera oscillation, and fall metrics."""
    if not samples:
        return {"n_samples": 0, "fell": True, "fall_reason": "no_samples"}

    t_all = np.array([s["t"] for s in samples], dtype=np.float64)
    z_all = np.array([s["base_pos"][2] for s in samples], dtype=np.float64)
    roll_all = np.array([s["base_rpy_deg"][0] for s in samples], dtype=np.float64)
    pitch_all = np.array([s["base_rpy_deg"][1] for s in samples], dtype=np.float64)
    body_floor_count = sum(int(s.get("body_floor_contacts", 0)) for s in samples)

    fall_reasons: List[str] = []
    if body_floor_count > 0:
        fall_reasons.append(f"body_floor_contact(n={body_floor_count})")
    if float(np.min(z_all)) < min_base_z_m:
        fall_reasons.append(f"base_z_min={float(np.min(z_all)):.3f}<{min_base_z_m}")
    max_abs_roll = float(np.max(np.abs(roll_all)))
    max_abs_pitch = float(np.max(np.abs(pitch_all)))
    if max_abs_roll > max_tilt_deg or max_abs_pitch > max_tilt_deg:
        fall_reasons.append(
            f"tilt(roll={max_abs_roll:.1f},pitch={max_abs_pitch:.1f})>{max_tilt_deg}"
        )

    mask = t_all >= float(steady_after_s)
    if steady_end_s is not None:
        mask &= t_all <= float(steady_end_s)
    ss = [s for s, m in zip(samples, mask) if m]
    if not ss:
        ss = samples[-max(1, len(samples) // 3):]

    vx = np.array([s["vel_body"][0] for s in ss], dtype=np.float64)
    vy = np.array([s["vel_body"][1] for s in ss], dtype=np.float64)
    wz = np.array([s["ang_vel_body"][2] for s in ss], dtype=np.float64)
    bz = np.array([s["base_pos"][2] for s in ss], dtype=np.float64)
    cam_pitch = np.array([s["cam_pitch_up_deg"] for s in ss], dtype=np.float64)
    cam_roll = np.array([s["cam_roll_deg"] for s in ss], dtype=np.float64)
    cam_z = np.array([s["cam_pos"][2] for s in ss], dtype=np.float64)

    p_start = np.array(ss[0]["base_pos"][:2], dtype=np.float64)
    p_end = np.array(ss[-1]["base_pos"][:2], dtype=np.float64)
    net_disp_xy = float(np.linalg.norm(p_end - p_start))
    net_dx = float(ss[-1]["base_pos"][0] - ss[0]["base_pos"][0])

    return {
        "n_samples_total": len(samples),
        "n_samples_steady": len(ss),
        "cmd": [float(cmd[0]), float(cmd[1]), float(cmd[2])],
        "vx_body_mps": _stats(vx),
        "vy_body_mps": _stats(vy),
        "wz_body_radps": _stats(wz),
        "vx_error_mps": float(np.mean(vx) - float(cmd[0])),
        "vy_error_mps": float(np.mean(vy) - float(cmd[1])),
        "wz_error_radps": float(np.mean(wz) - float(cmd[2])),
        "net_disp_xy_steady_m": net_disp_xy,
        "net_dx_steady_m": net_dx,
        "base_height_m": _stats(bz),
        "cam_pitch_up_deg": _stats(cam_pitch),
        "cam_roll_deg": _stats(cam_roll),
        "cam_height_m": _stats(cam_z),
        "body_floor_contacts": body_floor_count,
        "fell": len(fall_reasons) > 0,
        "fall_reason": "; ".join(fall_reasons) if fall_reasons else None,
    }


def compute_sudden_stop_metrics(
    samples: List[Dict[str, Any]],
    cmd: Sequence[float],
    cruise_s: float,
    steady_after_s: float,
    stop_vel_thresh_mps: float = 0.05,
    stop_sustain_s: float = 0.10,
    min_base_z_m: float = 0.16,
    max_tilt_deg: float = 60.0,
) -> Dict[str, Any]:
    """Compute cruise metrics plus braking stop distance, stop time, and pitch dip."""
    cruise = compute_steady_metrics(
        samples=samples,
        cmd=cmd,
        steady_after_s=steady_after_s,
        steady_end_s=cruise_s,
        min_base_z_m=min_base_z_m,
        max_tilt_deg=max_tilt_deg,
    )
    post = [s for s in samples if s["t"] >= float(cruise_s)]
    if not post:
        cruise.update(
            {
                "stop_time_s": None,
                "stop_distance_m": None,
                "stop_total_drift_m": None,
                "stop_cam_pitch_drop_deg": None,
            }
        )
        return cruise

    t0 = float(post[0]["t"])
    p0 = np.array(post[0]["base_pos"][:2], dtype=np.float64)
    speeds = np.array(
        [math.hypot(float(s["vel_body"][0]), float(s["vel_body"][1])) for s in post],
        dtype=np.float64,
    )
    times = np.array([float(s["t"]) - t0 for s in post], dtype=np.float64)

    stop_idx: Optional[int] = None
    for i in range(len(post)):
        if speeds[i] >= stop_vel_thresh_mps:
            continue
        # Require speed to stay below threshold for stop_sustain_s
        t_end_req = times[i] + stop_sustain_s
        sustained = True
        for j in range(i, len(post)):
            if times[j] > t_end_req:
                break
            if speeds[j] >= stop_vel_thresh_mps:
                sustained = False
                break
        if sustained:
            stop_idx = i
            break

    if stop_idx is not None:
        stop_time_s = float(times[stop_idx])
        p_stop = np.array(post[stop_idx]["base_pos"][:2], dtype=np.float64)
        stop_distance_m = float(np.linalg.norm(p_stop - p0))
    else:
        stop_time_s = None
        stop_distance_m = None

    p_final = np.array(post[-1]["base_pos"][:2], dtype=np.float64)
    stop_total_drift_m = float(np.linalg.norm(p_final - p0))

    cruise_pitch_mean = cruise["cam_pitch_up_deg"]["mean"]
    post_pitches = np.array([float(s["cam_pitch_up_deg"]) for s in post], dtype=np.float64)
    pitch_drop = (
        float(cruise_pitch_mean - np.min(post_pitches))
        if cruise_pitch_mean is not None and post_pitches.size > 0
        else None
    )

    cruise.update(
        {
            "stop_vel_thresh_mps": float(stop_vel_thresh_mps),
            "stop_time_s": stop_time_s,
            "stop_distance_m": stop_distance_m,
            "stop_total_drift_m": stop_total_drift_m,
            "stop_final_speed_mps": float(speeds[-1]),
            "stop_cam_pitch_drop_deg": pitch_drop,
        }
    )
    return cruise


def compare_200_vs_240(
    res_200: Dict[str, Dict[str, Any]],
    res_240: Dict[str, Dict[str, Any]],
    threshold_pct: float = 5.0,
) -> Dict[str, Any]:
    """Compare 200 Hz and 240 Hz results and check < 5% equivalence criterion."""
    checks: List[Dict[str, Any]] = []

    def _add_check(trial: str, metric: str, v200: Optional[float], v240: Optional[float]) -> None:
        if v200 is None or v240 is None:
            checks.append(
                {
                    "trial": trial,
                    "metric": metric,
                    "v200": v200,
                    "v240": v240,
                    "abs_diff": None,
                    "rel_diff_pct": None,
                    "within_threshold": False,
                }
            )
            return
        abs_diff = abs(v240 - v200)
        denom = max(abs(v200), 1e-6)
        rel_pct = abs_diff / denom * 100.0
        checks.append(
            {
                "trial": trial,
                "metric": metric,
                "v200": float(v200),
                "v240": float(v240),
                "abs_diff": float(abs_diff),
                "rel_diff_pct": float(rel_pct),
                "within_threshold": rel_pct < float(threshold_pct),
            }
        )

    if "straight_0p5" in res_200 and "straight_0p5" in res_240:
        a, b = res_200["straight_0p5"], res_240["straight_0p5"]
        _add_check("straight_0p5", "vx_body_mean_mps", a["vx_body_mps"]["mean"], b["vx_body_mps"]["mean"])
        _add_check("straight_0p5", "base_height_mean_m", a["base_height_m"]["mean"], b["base_height_m"]["mean"])
        _add_check("straight_0p5", "cam_pitch_std_deg", a["cam_pitch_up_deg"]["std"], b["cam_pitch_up_deg"]["std"])
        _add_check("straight_0p5", "cam_height_std_m", a["cam_height_m"]["std"], b["cam_height_m"]["std"])

    if "sudden_stop_0p8" in res_200 and "sudden_stop_0p8" in res_240:
        a, b = res_200["sudden_stop_0p8"], res_240["sudden_stop_0p8"]
        _add_check("sudden_stop_0p8", "cruise_vx_mean_mps", a["vx_body_mps"]["mean"], b["vx_body_mps"]["mean"])
        _add_check("sudden_stop_0p8", "stop_distance_m", a.get("stop_distance_m"), b.get("stop_distance_m"))
        _add_check("sudden_stop_0p8", "stop_time_s", a.get("stop_time_s"), b.get("stop_time_s"))

    valid_rel = [c["rel_diff_pct"] for c in checks if c["rel_diff_pct"] is not None]
    return {
        "threshold_pct": float(threshold_pct),
        "checks": checks,
        "max_rel_diff_pct": float(max(valid_rel)) if valid_rel else None,
        "equivalent": bool(checks) and all(c["within_threshold"] for c in checks),
    }


def compute_joint_metrics(
    t_s: np.ndarray,
    q_rad: np.ndarray,
    qd_radps: np.ndarray,
    joint_names: Sequence[str],
    steady_after_s: float,
    steady_end_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute per-joint range of motion [deg] and RMS velocity [rad/s] for steady and full windows.

    Args:
        t_s: Shape ``(N,)`` physics step timestamps in seconds.
        q_rad: Shape ``(N, J)`` joint angles in radians.
        qd_radps: Shape ``(N, J)`` joint angular velocities in rad/s.
        joint_names: Length-``J`` joint names (PhysX DOF order).
        steady_after_s: Start of steady window [s].
        steady_end_s: Optional end of steady window [s].
    """
    t_arr = np.asarray(t_s, dtype=np.float64)
    q_arr = np.asarray(q_rad, dtype=np.float64)
    qd_arr = np.asarray(qd_radps, dtype=np.float64)

    def _window_stats(mask: np.ndarray) -> Dict[str, Any]:
        idx = np.nonzero(mask)[0]
        if idx.size == 0:
            return {"n_steps": 0, "per_joint": {}, "groups": {}}
        qw = q_arr[idx]
        qdw = qd_arr[idx]
        rom_deg = np.rad2deg(np.max(qw, axis=0) - np.min(qw, axis=0))
        q_min_deg = np.rad2deg(np.min(qw, axis=0))
        q_max_deg = np.rad2deg(np.max(qw, axis=0))
        q_mean_deg = np.rad2deg(np.mean(qw, axis=0))
        rms_vel = np.sqrt(np.mean(qdw * qdw, axis=0))

        per_joint: Dict[str, Dict[str, float]] = {}
        for j, name in enumerate(joint_names):
            per_joint[str(name)] = {
                "rom_deg": float(rom_deg[j]),
                "rms_vel_radps": float(rms_vel[j]),
                "min_deg": float(q_min_deg[j]),
                "max_deg": float(q_max_deg[j]),
                "mean_deg": float(q_mean_deg[j]),
            }

        groups: Dict[str, Dict[str, float]] = {}
        for grp in ("hip", "thigh", "calf"):
            g_idx = [j for j, n in enumerate(joint_names) if f"_{grp}_" in str(n)]
            if g_idx:
                groups[grp] = {
                    "mean_rom_deg": float(np.mean(rom_deg[g_idx])),
                    "min_rom_deg": float(np.min(rom_deg[g_idx])),
                    "max_rom_deg": float(np.max(rom_deg[g_idx])),
                    "mean_rms_vel_radps": float(np.mean(rms_vel[g_idx])),
                    "max_rms_vel_radps": float(np.max(rms_vel[g_idx])),
                }
        return {"n_steps": int(idx.size), "per_joint": per_joint, "groups": groups}

    steady_mask = t_arr >= float(steady_after_s)
    if steady_end_s is not None:
        steady_mask &= t_arr <= float(steady_end_s)
    full_mask = np.ones(t_arr.shape[0], dtype=bool)
    return {
        "joint_names": [str(n) for n in joint_names],
        "steady_window_s": [float(steady_after_s), float(steady_end_s) if steady_end_s is not None else None],
        "steady": _window_stats(steady_mask),
        "full": _window_stats(full_mask),
    }


def compute_stepping_metrics(
    t_s: np.ndarray,
    foot_forces_n: np.ndarray,
    feet_order: Sequence[str],
    steady_after_s: float,
    steady_end_s: Optional[float] = None,
    contact_force_thresh_n: float = 0.5,
    debounce_min_steps: int = 8,
    physics_dt: float = 0.005,
) -> Dict[str, Any]:
    """Compute debounced per-foot stepping metrics in the steady window.

    A foot is in contact (stance) when ``force > contact_force_thresh_n``.
    A debounced lift-off is a stance-to-swing transition inside the steady window whose
    subsequent contiguous swing bout (``force <= contact_force_thresh_n``) lasts at
    least ``debounce_min_steps`` physics steps (default 8 steps = 40 ms at 200 Hz).
    """
    t_arr = np.asarray(t_s, dtype=np.float64)
    f_arr = np.asarray(foot_forces_n, dtype=np.float64)
    mask = t_arr >= float(steady_after_s)
    if steady_end_s is not None:
        mask &= t_arr <= float(steady_end_s)
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return {
            "feet_order": [str(f) for f in feet_order],
            "n_steady_steps": 0,
            "contact_force_thresh_n": float(contact_force_thresh_n),
            "debounce_min_steps": int(debounce_min_steps),
            "debounce_min_s": float(debounce_min_steps * physics_dt),
            "per_foot": {},
        }

    fw = f_arr[idx]
    contact = fw > float(contact_force_thresh_n)
    n_steps = int(contact.shape[0])
    per_foot: Dict[str, Dict[str, Any]] = {}
    for fi, fname in enumerate(feet_order):
        c = contact[:, fi]
        stance_duty = float(np.mean(c))
        # Find all contiguous swing bouts (c == False)
        swing = (~c).astype(np.int8)
        padded = np.concatenate([[0], swing, [0]])
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)

        debounced_bouts_s: List[float] = []
        complete_debounced_bouts_s: List[float] = []
        raw_swing_bouts = int(len(starts))
        for s_i, e_i in zip(starts, ends):
            # Require a true stance->swing transition (s_i > 0) for a lift-off inside the steady window
            if s_i == 0:
                continue
            length = int(e_i - s_i)
            if length >= int(debounce_min_steps):
                dur_s = float(length * physics_dt)
                debounced_bouts_s.append(dur_s)
                if e_i < n_steps:
                    complete_debounced_bouts_s.append(dur_s)

        # Use complete bouts when available so boundary truncation doesn't skew median; else all debounced bouts
        med_source = complete_debounced_bouts_s if complete_debounced_bouts_s else debounced_bouts_s
        per_foot[str(fname)] = {
            "debounced_liftoffs": int(len(debounced_bouts_s)),
            "median_swing_duration_s": float(np.median(med_source)) if med_source else None,
            "mean_swing_duration_s": float(np.mean(med_source)) if med_source else None,
            "stance_duty_factor": stance_duty,
            "raw_swing_bouts": raw_swing_bouts,
            "mean_contact_force_n": float(np.mean(fw[:, fi])),
            "max_contact_force_n": float(np.max(fw[:, fi])),
        }

    return {
        "feet_order": [str(f) for f in feet_order],
        "n_steady_steps": n_steps,
        "steady_duration_s": float(n_steps * physics_dt),
        "contact_force_thresh_n": float(contact_force_thresh_n),
        "debounce_min_steps": int(debounce_min_steps),
        "debounce_min_s": float(debounce_min_steps * physics_dt),
        "per_foot": per_foot,
    }
