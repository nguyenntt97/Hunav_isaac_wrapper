"""Shared stage, camera, frame-contract, skeleton, and gate helpers for Step 0 Part A.

Pure-Python / NumPy helpers at the top of this module can be imported and tested
without Isaac Sim. All Isaac Sim / USD / Replicator / Omni imports are deferred
inside functions so that SimulationApp is always booted first.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

# Extensions needed for omni.anim.behavior.core + navmesh + animation graph
BEHAVIOR_EXTENSIONS = (
    "omni.anim.behavior.bundle",
    "omni.anim.behavior.core",
    "omni.anim.behavior.schema",
    "omni.anim.navigation.bundle",
    "omni.anim.navigation.core",
    "omni.anim.asset",
)

ANIM_GRAPH_EXTENSIONS = (
    "omni.anim.graph.core",
    "omni.anim.graph.schema",
    "omni.anim.retarget.core",
)

# Standard Isaac People skeleton joint groups (matching common Hips/Spine/Arm/Leg names)
SMPLX_BODY_JOINTS = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

# Candidate leaf joint name patterns (case-insensitive substring / exact match)
# for mapping standard Isaac People rigs onto SMPL-X 22 body joints.
SMPLX_CANDIDATE_TOKENS: Dict[str, Tuple[str, ...]] = {
    "pelvis": ("pelvis", "hips", "hip"),
    "left_hip": ("l_thigh", "leftupleg", "left_upleg", "thigh_l"),
    "right_hip": ("r_thigh", "rightupleg", "right_upleg", "thigh_r"),
    "spine1": ("waist", "spine", "spine1", "spine_01"),
    "left_knee": ("l_calf", "leftleg", "left_leg", "calf_l", "leftknee"),
    "right_knee": ("r_calf", "rightleg", "right_leg", "calf_r", "rightknee"),
    "spine2": ("spine01", "spine1", "spine2", "spine_02"),
    "left_ankle": ("l_foot", "leftfoot", "left_foot", "foot_l", "leftankle"),
    "right_ankle": ("r_foot", "rightfoot", "right_foot", "foot_r", "rightankle"),
    "spine3": ("spine02", "spine2", "spine3", "spine_03", "chest"),
    "left_foot": ("l_toebase", "lefttoebase", "left_toebase", "ball_l", "lefttoe"),
    "right_foot": ("r_toebase", "righttoebase", "right_toebase", "ball_r", "righttoe"),
    "neck": ("necktwist01", "neck", "neck_01"),
    "left_collar": ("l_clavicle", "leftshoulder", "left_shoulder", "clavicle_l"),
    "right_collar": ("r_clavicle", "rightshoulder", "right_shoulder", "clavicle_r"),
    "head": ("head",),
    "left_shoulder": ("l_upperarm", "leftarm", "left_arm", "upperarm_l"),
    "right_shoulder": ("r_upperarm", "rightarm", "right_arm", "upperarm_r"),
    "left_elbow": ("l_forearm", "leftforearm", "left_forearm", "lowerarm_l", "leftelbow"),
    "right_elbow": ("r_forearm", "rightforearm", "right_forearm", "lowerarm_r", "rightelbow"),
    "left_wrist": ("l_hand", "lefthand", "left_hand", "hand_l", "leftwrist"),
    "right_wrist": ("r_hand", "righthand", "right_hand", "hand_r", "rightwrist"),
}

JOINT_GROUP_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("head", ("head", "neck", "eye", "jaw", "face", "facial", "ear", "nose", "brow", "lip", "tongue", "teeth")),
    ("feet", ("foot", "toe", "ankle", "ball", "heel")),
    ("legs", ("upleg", "thigh", "leg", "knee", "calf", "shin")),
    ("arms", ("shoulder", "clavicle", "upperarm", "arm", "forearm", "elbow", "hand", "wrist", "thumb", "index", "middle", "mid", "ring", "pinky", "finger")),
    ("torso", ("hips", "hip", "pelvis", "waist", "spine", "chest", "torso", "rib", "root")),
)


# ---------------------------------------------------------------------------
# Pure-Python config / JSON / math / camera / gate utilities (CPU-testable)
# ---------------------------------------------------------------------------


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def default_config_path() -> Path:
    """Return path to fb2_isaac/configs/probe_step0_a.yaml relative to this file."""
    return Path(__file__).resolve().parents[2] / "configs" / "probe_step0_a.yaml"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def write_probe_json(
    out_path: str | Path,
    probe_name: str,
    payload: Dict[str, Any],
    command: Optional[str] = None,
    log_tail: Optional[List[str]] = None,
) -> Path:
    """Write a standardized Step 0 probe JSON file."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "probe": probe_name,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": command if command is not None else " ".join(sys.argv),
        "log_tail": log_tail if log_tail is not None else [],
    }
    record.update(payload)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=False, default=_json_default)
    return p


def intrinsics_matrix(cam_cfg: Dict[str, Any]) -> np.ndarray:
    """Return 3x3 OpenCV pinhole intrinsics matrix K."""
    return np.array(
        [
            [float(cam_cfg["fx"]), 0.0, float(cam_cfg["cx"])],
            [0.0, float(cam_cfg["fy"]), float(cam_cfg["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def usd_camera_aperture_params(cam_cfg: Dict[str, Any]) -> Dict[str, float]:
    """Compute USD camera focal length, apertures, and aperture offsets [mm].

    Convention (OpenUSD GfCamera):
      filmback x spans [h_off - ha/2, h_off + ha/2] (right is +X)
      filmback y spans [v_off - va/2, v_off + va/2] (up is +Y)
      optical ray (0, 0, -1) lands at:
        u = W/2 - (W / ha) * h_off   => h_off = -(cx - W/2) * ha / W
        v = H/2 + (H / va) * v_off   => v_off = +(cy - H/2) * va / H

    Also reports the analytical square-pixel residual if a renderer forces
    fy_eff = fx (keeping focal_length and horizontal_aperture exact).
    """
    W = float(cam_cfg["width"])
    H = float(cam_cfg["height"])
    fx = float(cam_cfg["fx"])
    fy = float(cam_cfg["fy"])
    cx = float(cam_cfg["cx"])
    cy = float(cam_cfg["cy"])
    ha = float(cam_cfg.get("horizontal_aperture_mm", 20.955))

    focal_mm = fx * ha / W
    va = focal_mm * H / fy  # exact non-square vertical aperture [mm]
    va_square = ha * (H / W)

    h_off = -((cx - W * 0.5) / W) * ha
    v_off = +((cy - H * 0.5) / H) * va
    v_off_square = +((cy - H * 0.5) / H) * va_square

    # Evaluate corner + centre pixel residual under square-pixel assumption (fy_eff = fx)
    # For a 3D ray whose true projection hits pixel (u, v):
    #   y_norm = (v - cy) / fy  -> under square pixel: v_sq = cy + fx * y_norm
    corners_and_center = [
        (0.0, 0.0),
        (W - 1.0, 0.0),
        (0.0, H - 1.0),
        (W - 1.0, H - 1.0),
        (W * 0.5, H * 0.5),
    ]
    sq_errs = []
    for u, v in corners_and_center:
        v_sq = cy + (fx / fy) * (v - cy)
        sq_errs.append(abs(v_sq - v))

    return {
        "width": int(W),
        "height": int(H),
        "focal_length_mm": focal_mm,
        "horizontal_aperture_mm": ha,
        "vertical_aperture_mm": va,
        "vertical_aperture_square_mm": va_square,
        "horizontal_aperture_offset_mm": h_off,
        "vertical_aperture_offset_mm": v_off,
        "vertical_aperture_offset_square_mm": v_off_square,
        "fx_fy_ratio": fx / fy,
        "square_pixel_max_corner_err_px": float(max(sq_errs)),
    }


def tilt_angles(u: Sequence[float]) -> Tuple[float, float]:
    """Return (pitch_deg, roll_deg) of world-up vector expressed in OpenCV camera frame.

    Matches the convention: u = R_w_cv.T @ [0, 0, 1],
    pitch > 0 means camera looks up (world-up leans toward +z_cv),
    roll > 0 means world-up leans toward +x_cv (camera rolled counter-clockwise).
    """
    return (
        math.degrees(math.atan2(float(u[2]), -float(u[1]))),
        math.degrees(math.atan2(float(u[0]), -float(u[1]))),
    )


def camera_rotation_world_from_mount(
    pitch_up_deg: float, roll_deg: float = 0.0, yaw_deg: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (R_w_usd, R_w_cv) 3x3 column-vector rotation matrices.

    World frame: right-handed Z-up (+X forward, +Y left, +Z up).
    USD camera frame: +X right, +Y up, -Z forward.
    OpenCV camera frame: +X right, +Y down, +Z forward.
    Contract: R_w_cv = R_w_usd @ diag(1, -1, -1).
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_up_deg)
    roll = math.radians(roll_deg)

    # Forward direction in world (yaw around +Z, then pitch up toward +Z)
    fwd = np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
        ],
        dtype=np.float64,
    )
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)

    # Apply roll around optical forward (+z_cv): positive roll tilts world-up toward +x_cv
    cr, sr = math.cos(roll), math.sin(roll)
    right_r = cr * right - sr * up
    up_r = sr * right + cr * up

    # OpenCV columns: [right, down, forward]
    R_w_cv = np.column_stack([right_r, -up_r, fwd])
    # USD columns: [right, up, -forward] = R_w_cv @ diag(1, -1, -1)
    R_w_usd = R_w_cv @ np.diag([1.0, -1.0, -1.0])
    return R_w_usd, R_w_cv


def usd_to_cv_rotation(R_w_usd: np.ndarray) -> np.ndarray:
    """Apply DESIGN.md §4.1 camera frame contract: R_w_cv = R_w_usd @ diag(1, -1, -1)."""
    return np.asarray(R_w_usd, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0])


def project_points_cv(
    pts_w: np.ndarray, K: np.ndarray, R_w_cv: np.ndarray, t_w: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) world points into OpenCV pixel coordinates (u, v) and depth z_cv."""
    pts_w = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    t_w = np.asarray(t_w, dtype=np.float64).reshape(3)
    pts_c = (pts_w - t_w) @ R_w_cv  # equivalent to (R_w_cv.T @ (p - t)).T
    z = pts_c[:, 2]
    safe_z = np.where(np.abs(z) > 1e-9, z, 1e-9)
    u = K[0, 0] * (pts_c[:, 0] / safe_z) + K[0, 2]
    v = K[1, 1] * (pts_c[:, 1] / safe_z) + K[1, 2]
    return np.column_stack([u, v]), z


def backproject_pixel_cv(
    u: float, v: float, depth_m: float, K: np.ndarray, R_w_cv: np.ndarray, t_w: np.ndarray
) -> np.ndarray:
    """Back-project a pixel (u, v) with optical-axis depth_m into world 3D."""
    x_c = (float(u) - K[0, 2]) * float(depth_m) / K[0, 0]
    y_c = (float(v) - K[1, 2]) * float(depth_m) / K[1, 1]
    p_c = np.array([x_c, y_c, float(depth_m)], dtype=np.float64)
    return np.asarray(R_w_cv, dtype=np.float64) @ p_c + np.asarray(t_w, dtype=np.float64)


def compare_projection_matrix_to_K(
    proj_4x4: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    row_major_usd: bool = True,
) -> Dict[str, Any]:
    """Compare a Replicator/USD 4x4 projection matrix against pinhole K at 4 corners + centre.

    Returns max pixel error across the 5 test points at depth z_cv = 2.0 m.
    OpenUSD / Isaac Sim camera_params stores clip-space projection in row-vector form
    (p_clip = p_usd @ P) or column-vector form (p_clip = P @ p_usd); we test the
    specified convention and also auto-check transpose if row-major is degenerate.
    """
    P = np.asarray(proj_4x4, dtype=np.float64).reshape(4, 4)
    # In row-vector form p_clip = [x, y, z, 1] @ P, perspective divide gives w = z * P[2, 3]
    if row_major_usd and abs(P[2, 3]) < 1e-9 and abs(P[3, 2]) > 1e-9:
        P = P.T
    elif not row_major_usd:
        P = P.T

    test_pixels = [
        ("top_left", 0.0, 0.0),
        ("top_right", float(width - 1), 0.0),
        ("bottom_left", 0.0, float(height - 1)),
        ("bottom_right", float(width - 1), float(height - 1)),
        ("center", width * 0.5, height * 0.5),
    ]
    z_cv = 2.0
    per_point = []
    max_err = 0.0
    for name, u_ref, v_ref in test_pixels:
        x_cv = (u_ref - K[0, 2]) * z_cv / K[0, 0]
        y_cv = (v_ref - K[1, 2]) * z_cv / K[1, 1]
        # Convert OpenCV cam point to USD cam point: diag(1, -1, -1)
        p_usd = np.array([x_cv, -y_cv, -z_cv, 1.0], dtype=np.float64)
        clip = p_usd @ P
        ndc_x = clip[0] / clip[3]
        ndc_y = clip[1] / clip[3]
        u_proj = (ndc_x + 1.0) * 0.5 * width
        v_proj = (1.0 - ndc_y) * 0.5 * height
        err = math.hypot(u_proj - u_ref, v_proj - v_ref)
        max_err = max(max_err, err)
        per_point.append(
            {
                "name": name,
                "u_ref": u_ref,
                "v_ref": v_ref,
                "u_proj": float(u_proj),
                "v_proj": float(v_proj),
                "err_px": float(err),
            }
        )
    return {"max_err_px": float(max_err), "points": per_point}


def compute_knee_flexion_deg(
    hip_xyz: np.ndarray, knee_xyz: np.ndarray, ankle_xyz: np.ndarray
) -> np.ndarray:
    """Compute knee flexion angle in degrees (0 = straight leg, >0 = flexed).

    Inputs have shape (..., 3).
    """
    v1 = np.asarray(hip_xyz, dtype=np.float64) - np.asarray(knee_xyz, dtype=np.float64)
    v2 = np.asarray(ankle_xyz, dtype=np.float64) - np.asarray(knee_xyz, dtype=np.float64)
    n1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    n2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    cos_a = np.sum((v1 / np.maximum(n1, 1e-9)) * (v2 / np.maximum(n2, 1e-9)), axis=-1)
    interior_deg = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
    return 180.0 - interior_deg


def compute_stance_foot_speed(
    left_foot_xyz: np.ndarray,
    right_foot_xyz: np.ndarray,
    dt: float,
    floor_z: float = 0.0,
    thresh_m: float = 0.05,
) -> Dict[str, Any]:
    """Compute G2 stance-foot horizontal speed median [m/s].

    At each frame t, selects the lower of left/right foot joints. Frames where
    that foot is within `thresh_m` of `floor_z` count as stance frames. If the
    joint's rest height is above `floor_z + thresh_m` (e.g. ankle joint ~8 cm),
    falls back to `min_z + thresh_m` and flags `used_relative_floor=True`.
    """
    lf = np.asarray(left_foot_xyz, dtype=np.float64)
    rf = np.asarray(right_foot_xyz, dtype=np.float64)
    T = min(len(lf), len(rf))
    if T < 2:
        return {
            "median_mps": float("nan"),
            "p90_mps": float("nan"),
            "stance_frames": 0,
            "used_relative_floor": False,
        }
    lf, rf = lf[:T], rf[:T]
    v_l = np.linalg.norm(np.diff(lf[:, :2], axis=0), axis=1) / dt
    v_r = np.linalg.norm(np.diff(rf[:, :2], axis=0), axis=1) / dt
    z_l = 0.5 * (lf[:-1, 2] + lf[1:, 2])
    z_r = 0.5 * (rf[:-1, 2] + rf[1:, 2])

    use_left = z_l <= z_r
    z_low = np.where(use_left, z_l, z_r)
    v_low = np.where(use_left, v_l, v_r)

    mask = (z_low - floor_z) <= thresh_m
    used_rel = False
    z_ref = floor_z
    if not np.any(mask):
        z_ref = float(np.percentile(z_low, 5))
        mask = (z_low - z_ref) <= thresh_m
        used_rel = True

    speeds = v_low[mask]
    return {
        "median_mps": float(np.median(speeds)) if len(speeds) else float("nan"),
        "p90_mps": float(np.percentile(speeds, 90)) if len(speeds) else float("nan"),
        "stance_frames": int(np.sum(mask)),
        "total_frames": int(T - 1),
        "min_foot_z_m": float(np.min(z_low)),
        "z_ref_m": float(z_ref),
        "used_relative_floor": used_rel,
    }


def check_wall_penetration(
    xy_traj: np.ndarray, wall_cfg: Dict[str, Any], person_radius_m: float = 0.30
) -> Dict[str, Any]:
    """Count frames where trajectory penetrates the wall AABB or violates person radius."""
    xy = np.asarray(xy_traj, dtype=np.float64).reshape(-1, 2)
    x0, x1 = float(wall_cfg["x_min"]), float(wall_cfg["x_max"])
    y0, y1 = float(wall_cfg["y_min"]), float(wall_cfg["y_max"])

    # Exact AABB penetration
    in_aabb = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    # Signed distance to AABB
    dx = np.maximum(np.maximum(x0 - xy[:, 0], 0.0), xy[:, 0] - x1)
    dy = np.maximum(np.maximum(y0 - xy[:, 1], 0.0), xy[:, 1] - y1)
    dist = np.hypot(dx, dy)
    in_radius = dist < person_radius_m
    return {
        "aabb_penetrations": int(np.sum(in_aabb)),
        "radius_penetrations": int(np.sum(in_radius)),
        "min_wall_clearance_m": float(np.min(dist)) if len(dist) else float("inf"),
    }


def classify_joint_group(joint_name: str) -> str:
    """Classify a skeleton joint name into {head, torso, arms, legs, feet, other}."""
    leaf = joint_name.split("/")[-1].lower()
    for group, tokens in JOINT_GROUP_RULES:
        if any(tok in leaf for tok in tokens):
            return group
    return "other"


def map_joints_to_smplx(joint_names: Sequence[str]) -> Dict[str, Optional[str]]:
    """Propose a mapping from SMPL-X 22 body joints to Isaac skeleton joint names."""
    leaves = [(name, name.split("/")[-1].lower()) for name in joint_names]
    mapping: Dict[str, Optional[str]] = {}
    used: set[str] = set()

    for smplx_name in SMPLX_BODY_JOINTS:
        tokens = SMPLX_CANDIDATE_TOKENS[smplx_name]
        matched: Optional[str] = None
        # Pass 1: exact leaf match in preference order
        for tok in tokens:
            for full, leaf in leaves:
                if leaf == tok and full not in used:
                    matched = full
                    break
            if matched:
                break
        # Pass 2: suffix / substring match
        if matched is None:
            for tok in tokens:
                for full, leaf in leaves:
                    if (leaf.endswith(tok) or tok in leaf) and full not in used:
                        matched = full
                        break
                if matched:
                    break
        mapping[smplx_name] = matched
        if matched is not None:
            used.add(matched)
    return mapping


def decide_p2_winner(
    a_pass: bool, b_pass: bool, a_g2_median: float, b_g2_median: float
) -> str:
    """Apply DESIGN.md / Step 0 decision rule for P2."""
    if a_pass and not b_pass:
        return "a"
    if b_pass and not a_pass:
        return "b"
    if a_pass and b_pass:
        return "a" if a_g2_median <= b_g2_median else "b"
    return "neither"


def quat_xyzw_to_yaw(q: Sequence[float]) -> float:
    """Extract yaw [rad] around +Z from quaternion (x, y, z, w)."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def unwrap_angle_deg(angles_rad: Sequence[float]) -> np.ndarray:
    """Unwrap radians and convert to degrees."""
    return np.degrees(np.unwrap(np.asarray(angles_rad, dtype=np.float64)))


def save_mp4(frames_rgb: Sequence[np.ndarray], out_path: str | Path, fps: int = 30) -> Dict[str, Any]:
    """Encode a list of RGB uint8 frames to MP4 (or MJPG AVI fallback on no-ffmpeg hosts)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames_rgb:
        return {"saved": False, "path": str(out), "frames": 0, "error": "no frames"}

    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(out), fps=fps, codec="libx264", macro_block_size=1) as w:
            for fr in frames_rgb:
                w.append_data(np.asarray(fr, dtype=np.uint8)[..., :3])
        if out.is_file() and out.stat().st_size > 0:
            return {"saved": True, "path": str(out), "frames": len(frames_rgb), "backend": "imageio"}
    except Exception as exc_imageio:
        err_imageio = str(exc_imageio)
    else:
        err_imageio = "empty output"

    try:
        import cv2

        h, w_img = frames_rgb[0].shape[:2]
        for candidate, fourcc_str, backend in (
            (out, "mp4v", "cv2_mp4v"),
            (out.with_suffix(".avi"), "MJPG", "cv2_mjpg_avi"),
        ):
            vw = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*fourcc_str), float(fps), (w_img, h))
            if not vw.isOpened():
                vw.release()
                continue
            for fr in frames_rgb:
                vw.write(cv2.cvtColor(np.asarray(fr, dtype=np.uint8)[..., :3], cv2.COLOR_RGB2BGR))
            vw.release()
            if candidate.is_file() and candidate.stat().st_size > 0:
                return {
                    "saved": True,
                    "path": str(candidate),
                    "frames": len(frames_rgb),
                    "backend": backend,
                }
        return {
            "saved": False,
            "path": str(out),
            "frames": len(frames_rgb),
            "error": f"imageio={err_imageio}; cv2 writers failed to open",
        }
    except Exception as exc_cv2:
        return {
            "saved": False,
            "path": str(out),
            "frames": len(frames_rgb),
            "error": f"imageio={err_imageio}; cv2={exc_cv2}",
        }


def save_png(img_rgb: np.ndarray, out_path: str | Path) -> Path:
    """Save RGB uint8 array as PNG."""
    from PIL import Image

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(img_rgb, dtype=np.uint8)[..., :3]).save(str(out))
    return out


# ---------------------------------------------------------------------------
# Isaac Sim / USD / Replicator helpers (require booted SimulationApp)
# ---------------------------------------------------------------------------


def boot_simulation_app(cfg: Dict[str, Any], extensions: Sequence[str] = ()) -> Any:
    """Boot headless Isaac Sim 6.2 on GPU 0 only and enable requested extensions."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    sim_cfg = cfg["sim"]
    cam_cfg = cfg["camera"]
    app = SimulationApp(
        {
            "headless": bool(sim_cfg.get("headless", True)),
            "multi_gpu": bool(sim_cfg.get("multi_gpu", False)),
            "active_gpu": int(sim_cfg.get("active_gpu", 0)),
            "width": int(cam_cfg["width"]),
            "height": int(cam_cfg["height"]),
        }
    )
    if extensions:
        import omni.kit.app

        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        for ext in extensions:
            try:
                ext_mgr.set_extension_enabled_immediate(ext, True)
            except Exception as exc:
                print(f"[common] WARNING: failed to enable extension {ext}: {exc}", flush=True)
    return app


def get_assets_root() -> str:
    """Resolve Isaac Sim 6.2 assets root path."""
    from isaacsim.storage.native import get_assets_root_path

    root = get_assets_root_path()
    if not root:
        raise RuntimeError("get_assets_root_path() returned empty/None")
    return str(root).rstrip("/")


def wait_stage_loaded(app: Any, min_updates: int = 20, max_updates: int = 3000) -> int:
    """Pump Kit updates until pending stage asset loads drain."""
    import omni.usd

    ctx = omni.usd.get_context()
    for i in range(max_updates):
        app.update()
        _, _, total = ctx.get_stage_loading_status()
        if i >= min_updates and total == 0:
            return i + 1
    return max_updates


def build_base_stage(cfg: Dict[str, Any]) -> Any:
    """Create a fresh Z-up, metres stage with flat Mesh floor, straight Mesh wall, and lights."""
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    stage.DefinePrim("/World", "Xform")
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    st = cfg["stage"]
    _create_floor_mesh(
        stage,
        "/World/Floor",
        st["floor_min_xy"],
        st["floor_max_xy"],
        float(st["floor_z"]),
        float(st["floor_cell_m"]),
    )
    _create_box_mesh(
        stage,
        "/World/Wall",
        st["wall"]["x_min"],
        st["wall"]["x_max"],
        st["wall"]["y_min"],
        st["wall"]["y_max"],
        st["wall"]["z_min"],
        st["wall"]["z_max"],
        display_color=(0.75, 0.72, 0.68),
        collider=True,
    )

    # Dome light + distant sun light
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(650.0)
    sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/DistantLight"))
    sun.CreateIntensityAttr(1500.0)
    UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(45.0, 20.0, 35.0))

    return stage


def _create_floor_mesh(
    stage: Any,
    path: str,
    min_xy: Sequence[float],
    max_xy: Sequence[float],
    z: float,
    cell: float,
) -> Any:
    """Create subdivided UsdGeom.Mesh floor with static collider (required by navmesh baker)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    min_x, min_y = float(min_xy[0]), float(min_xy[1])
    max_x, max_y = float(max_xy[0]), float(max_xy[1])
    cols = max(1, int(math.ceil((max_x - min_x) / float(cell))))
    rows = max(1, int(math.ceil((max_y - min_y) / float(cell))))
    dx = (max_x - min_x) / cols
    dy = (max_y - min_y) / rows

    pts = [
        Gf.Vec3f(min_x + c * dx, min_y + r * dy, z)
        for r in range(rows + 1)
        for c in range(cols + 1)
    ]
    counts: List[int] = []
    indices: List[int] = []
    stride = cols + 1
    for r in range(rows):
        for c in range(cols):
            bl = r * stride + c
            br = bl + 1
            tl = bl + stride
            tr = tl + 1
            counts.extend((3, 3))
            indices.extend((bl, br, tr, bl, tr, tl))

    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(min_x, min_y, z), Gf.Vec3f(max_x, max_y, z)])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.46, 0.48)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh.GetPrim()


def _create_box_mesh(
    stage: Any,
    path: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    display_color: Tuple[float, float, float] = (0.7, 0.7, 0.7),
    collider: bool = True,
) -> Any:
    """Author an axis-aligned box as a UsdGeom.Mesh (visible to navmesh baker and PhysX)."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    pts = [
        Gf.Vec3f(x0, y0, z0),  # 0
        Gf.Vec3f(x1, y0, z0),  # 1
        Gf.Vec3f(x1, y1, z0),  # 2
        Gf.Vec3f(x0, y1, z0),  # 3
        Gf.Vec3f(x0, y0, z1),  # 4
        Gf.Vec3f(x1, y0, z1),  # 5
        Gf.Vec3f(x1, y1, z1),  # 6
        Gf.Vec3f(x0, y1, z1),  # 7
    ]
    # Outward-facing quads (right-hand rule)
    quads = [
        (0, 3, 2, 1),  # -Z
        (4, 5, 6, 7),  # +Z
        (0, 1, 5, 4),  # -Y
        (2, 3, 7, 6),  # +Y
        (0, 4, 7, 3),  # -X
        (1, 2, 6, 5),  # +X
    ]
    counts = [4] * len(quads)
    indices = [idx for q in quads for idx in q]

    mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateExtentAttr([Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y1, z1)])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*display_color)])
    if collider:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    return mesh.GetPrim()


def create_d435i_camera(
    stage: Any,
    prim_path: str,
    cam_cfg: Dict[str, Any],
    position_local: Sequence[float],
    pitch_up_deg: Optional[float] = None,
    roll_deg: Optional[float] = None,
    yaw_deg: float = 0.0,
) -> Tuple[Any, Dict[str, float]]:
    """Define a USD camera matching DESIGN.md §4.3 intrinsics and pose."""
    from pxr import Gf, Sdf, UsdGeom

    params = usd_camera_aperture_params(cam_cfg)
    cam = UsdGeom.Camera.Define(stage, Sdf.Path(prim_path))
    cam.GetFocalLengthAttr().Set(params["focal_length_mm"])
    cam.GetHorizontalApertureAttr().Set(params["horizontal_aperture_mm"])
    cam.GetVerticalApertureAttr().Set(params["vertical_aperture_mm"])
    cam.GetHorizontalApertureOffsetAttr().Set(params["horizontal_aperture_offset_mm"])
    cam.GetVerticalApertureOffsetAttr().Set(params["vertical_aperture_offset_mm"])
    cam.GetClippingRangeAttr().Set(
        Gf.Vec2f(float(cam_cfg.get("clip_near_m", 0.05)), float(cam_cfg.get("clip_far_m", 100.0)))
    )

    p_deg = float(cam_cfg["pitch_up_deg"] if pitch_up_deg is None else pitch_up_deg)
    r_deg = float(cam_cfg.get("roll_deg", 0.0) if roll_deg is None else roll_deg)
    R_w_usd, _ = camera_rotation_world_from_mount(p_deg, r_deg, yaw_deg)

    # Row-vector Gf.Matrix4d: rows 0..2 are local X, Y, Z axes in parent frame; row 3 is translation
    m = Gf.Matrix4d(
        float(R_w_usd[0, 0]), float(R_w_usd[1, 0]), float(R_w_usd[2, 0]), 0.0,
        float(R_w_usd[0, 1]), float(R_w_usd[1, 1]), float(R_w_usd[2, 1]), 0.0,
        float(R_w_usd[0, 2]), float(R_w_usd[1, 2]), float(R_w_usd[2, 2]), 0.0,
        float(position_local[0]), float(position_local[1]), float(position_local[2]), 1.0,
    )
    xf = UsdGeom.Xformable(cam.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)
    return cam, params


def get_camera_world_pose_cv(stage: Any, cam_prim_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read (R_w_usd, R_w_cv, t_w) of a USD camera prim in world coordinates."""
    from pxr import Usd, UsdGeom

    prim = stage.GetPrimAtPath(cam_prim_path)
    mat = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
    M = np.array(mat, dtype=np.float64)
    # Row-vector transform: columns of R_w_usd are rows 0..2 of M
    R_w_usd = M[:3, :3].T
    # Orthonormalize against numerical scale/shear
    u_s, _, vt_s = np.linalg.svd(R_w_usd)
    R_w_usd = u_s @ vt_s
    if np.linalg.det(R_w_usd) < 0:
        u_s[:, -1] *= -1.0
        R_w_usd = u_s @ vt_s
    t_w = M[3, :3].copy()
    R_w_cv = usd_to_cv_rotation(R_w_usd)
    return R_w_usd, R_w_cv, t_w


def add_semantic_label(prim: Any, label: str) -> None:
    """Attach a Replicator semantic label ('class' = label) to a prim."""
    try:
        from isaacsim.core.utils.semantics import add_update_semantics

        add_update_semantics(prim, semantic_label=label, type_label="class")
        return
    except Exception:
        pass
    try:
        import omni.replicator.core as rep

        with rep.get.prim_at_path(prim.GetPath().pathString):
            rep.modify.semantics([("class", label)])
        return
    except Exception:
        pass
    from pxr import Semantics

    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr("class")
    sem.CreateSemanticDataAttr(label)


def find_skelroot_and_skeleton(character_prim: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Locate the first SkelRoot and Skeleton prims under a character root prim."""
    from pxr import Usd

    skelroot = None
    skeleton = None
    for prim in Usd.PrimRange(character_prim):
        pstr = prim.GetPath().pathString
        if "Looks" in pstr or "CharacterAnimation" in pstr:
            continue
        tname = prim.GetTypeName()
        if tname == "SkelRoot" and skelroot is None:
            skelroot = prim
        elif tname == "Skeleton" and skeleton is None:
            skeleton = prim
    return skelroot, skeleton


def suppress_navmesh_debug_overlays() -> None:
    """Disable crowd & navmesh debug geometry overlays in both carb setting trees."""
    import carb.settings

    settings = carb.settings.get_settings()
    keys = (
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showAgentBounds",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showObstacleBounds",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showAgentDistanceField",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showObstacleDistanceField",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showAreaDistanceField",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showBorderDistanceField",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showClearanceField",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showVisibilityLines",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showAgentPaths",
        "/exts/omni.anim.behavior.core/displayCrowdSimulation/showAgentGoals",
        "/exts/omni.anim.navigation.core/navMesh/viewNavMesh",
        "/exts/omni.anim.navigation.core/navMesh/config/vizGeomEnable",
        "/exts/omni.anim.navigation.core/navMesh/config/vizSurfaceEnable",
        "/exts/omni.anim.navigation.core/navMesh/config/vizOutlineEnable",
        "/exts/omni.anim.navigation.core/navMesh/config/vizOutlineBorderOnly",
    )
    for k in keys:
        settings.set(k, False)
        settings.set("/persistent" + k, False)


def configure_and_bake_navmesh(stage: Any, cfg: Dict[str, Any], app: Any) -> Dict[str, Any]:
    """Configure navmesh settings (in centimetres), create volume, and bake."""
    import carb.settings
    import omni.anim.navigation.core as nav
    import omni.kit.commands
    from pxr import Gf, Sdf

    nav_cfg = cfg["navmesh"]
    st = cfg["stage"]
    suppress_navmesh_debug_overlays()

    # Author customLayerData + live carb settings (cm units!)
    layer = stage.GetRootLayer()
    custom = dict(layer.customLayerData)
    usd_nav = {
        k: v
        for k, v in nav_cfg.items()
        if k not in ("volume_padding_xy_m", "volume_height_m")
    }
    usd_nav["areas"] = {
        "0": {"areaName": "Walkable", "color": Gf.Vec3f(0.2, 0.8, 1.0), "defaultCost": 1.0},
        "1": {"areaName": "NotWalkable", "color": Gf.Vec3f(1.0, 0.0, 0.0), "defaultCost": -1.0},
    }
    custom["navmeshSettings"] = usd_nav
    layer.customLayerData = custom

    carb_s = carb.settings.get_settings()
    prefix = "/exts/omni.anim.navigation.core/navMesh/config"
    for k, v in usd_nav.items():
        if k == "areas":
            continue
        if isinstance(v, bool):
            carb_s.set(f"{prefix}/{k}", bool(v))
            carb_s.set(f"/persistent{prefix}/{k}", bool(v))
        else:
            carb_s.set(f"{prefix}/{k}", float(v))
            carb_s.set(f"/persistent{prefix}/{k}", float(v))

    # Create / size NavMeshVolume to cover floor
    pad = float(nav_cfg.get("volume_padding_xy_m", 2.0))
    h_vol = float(nav_cfg.get("volume_height_m", 6.0))
    min_x, min_y = float(st["floor_min_xy"][0]), float(st["floor_min_xy"][1])
    max_x, max_y = float(st["floor_max_xy"][0]), float(st["floor_max_xy"][1])
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    cz = float(st["floor_z"]) + 0.5 * h_vol - 1.0
    sx = (max_x - min_x) + 2.0 * pad
    sy = (max_y - min_y) + 2.0 * pad

    existing = [p for p in stage.TraverseAll() if p.GetTypeName() == "NavMeshVolume"]
    if not existing:
        omni.kit.commands.execute(
            "CreateNavMeshVolumeCommand",
            parent_prim_path=Sdf.Path("/World"),
            position=Gf.Vec3d(cx, cy, cz),
        )
        existing = [p for p in stage.TraverseAll() if p.GetTypeName() == "NavMeshVolume"]
    if not existing:
        raise RuntimeError("CreateNavMeshVolumeCommand did not create a NavMeshVolume")

    vol = existing[0]
    vol.GetAttribute("xformOp:translate").Set(Gf.Vec3d(cx, cy, cz))
    vol.GetAttribute("xformOp:scale").Set(Gf.Vec3f(sx, sy, h_vol))

    for _ in range(30):
        app.update()

    iface = nav.acquire_interface()
    t0 = time.perf_counter()
    iface.start_navmesh_baking_and_wait()
    bake_s = time.perf_counter() - t0
    nm = iface.get_navmesh()
    success = nm is not None

    return {
        "success": bool(success),
        "bake_time_s": float(bake_s),
        "extent_m": [float(sx), float(sy), float(h_vol)],
        "volume_center_m": [float(cx), float(cy), float(cz)],
        "settings_cm": {
            k: v
            for k, v in nav_cfg.items()
            if k not in ("volume_padding_xy_m", "volume_height_m")
        },
    }


def load_motion_library(stage: Any, assets_root: str, cfg: Dict[str, Any]) -> str:
    """Payload HumanMotionLibrary.usd onto /World/HumanMotionLibrary."""
    lib_path = "/World/HumanMotionLibrary"
    prim = stage.DefinePrim(lib_path)
    url = f"{assets_root.rstrip('/')}/{cfg['assets']['motion_library']}"
    if not prim.HasAuthoredPayloads():
        prim.GetPayloads().AddPayload(url)
    return lib_path


def resolve_character_url(assets_root: str, char_name: str, cfg: Dict[str, Any]) -> str:
    """Resolve character folder/name to its USD URL under Isaac/People/Characters/."""
    if char_name.startswith("http") or char_name.startswith("omniverse://") or char_name.endswith(".usd"):
        return char_name
    base = f"{assets_root.rstrip('/')}/{cfg['assets']['characters_dir'].strip('/')}"
    return f"{base}/{char_name}/{char_name}.usd"


def extract_agent_world_joints(
    agent: Any, skeleton_prim: Any
) -> Tuple[List[str], np.ndarray]:
    """Read all joint world positions (N, 3) from a live IBehaviorAgent.

    Tries agent.get_joint_world_transform first; falls back to composing
    agent.get_joint_local_transform along the UsdSkel.Topology parent chain
    and transforming by the agent's Fabric world pose.
    """
    import carb
    from pxr import Gf, UsdSkel

    skel = UsdSkel.Skeleton(skeleton_prim)
    joint_names = list(skel.GetJointsAttr().Get() or [])
    n = len(joint_names)
    if n == 0:
        return [], np.zeros((0, 3), dtype=np.float64)

    # Try direct world transform API if exposed on IBehaviorAgent
    if hasattr(agent, "get_joint_world_transform"):
        pts = np.zeros((n, 3), dtype=np.float64)
        ok_all = True
        for i in range(n):
            t = carb.Float3(0.0, 0.0, 0.0)
            r = carb.Float4(0.0, 0.0, 0.0, 1.0)
            try:
                ok = agent.get_joint_world_transform(i, t, r)
            except Exception:
                ok = False
            if not ok:
                ok_all = False
                break
            pts[i] = [float(t[0]), float(t[1]), float(t[2])]
        if ok_all:
            return joint_names, pts

    # Fallback: compose local joint transforms along topology + Fabric root world pose
    topo = UsdSkel.Topology(joint_names)
    local_mats: List[Gf.Matrix4d] = []
    for i in range(n):
        t = carb.Float3(0.0, 0.0, 0.0)
        r = carb.Float4(0.0, 0.0, 0.0, 1.0)
        ok = False
        if hasattr(agent, "get_joint_local_transform"):
            try:
                ok = bool(agent.get_joint_local_transform(i, t, r))
            except Exception:
                ok = False
        if ok:
            quat = Gf.Quatd(float(r[3]), float(r[0]), float(r[1]), float(r[2]))
            mat = Gf.Matrix4d(1.0)
            mat.SetRotate(quat)
            mat.SetTranslateOnly(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
            local_mats.append(mat)
        else:
            local_mats.append(Gf.Matrix4d(1.0))

    # Root world transform from Fabric
    wt = agent.get_world_translation()
    wr = agent.get_world_rotation()  # (x, y, z, w)
    root_mat = Gf.Matrix4d(1.0)
    root_mat.SetRotate(Gf.Quatd(float(wr[3]), float(wr[0]), float(wr[1]), float(wr[2])))
    root_mat.SetTranslateOnly(Gf.Vec3d(float(wt[0]), float(wt[1]), float(wt[2])))

    world_mats: List[Optional[Gf.Matrix4d]] = [None] * n
    pts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        parent = topo.GetParent(i)
        if parent < 0:
            wm = local_mats[i] * root_mat
        else:
            wm = local_mats[i] * world_mats[parent]
        world_mats[i] = wm
        tr = wm.ExtractTranslation()
        pts[i] = [float(tr[0]), float(tr[1]), float(tr[2])]
    return joint_names, pts


def extract_usd_skel_world_joints(
    stage: Any, skelroot_prim: Any, skeleton_prim: Any, time_code: Any = None
) -> Tuple[List[str], np.ndarray]:
    """Read all joint world positions (N, 3) from USD UsdSkel.Cache (non-Fabric poses)."""
    from pxr import Usd, UsdGeom, UsdSkel

    tc = Usd.TimeCode.Default() if time_code is None else time_code
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(skelroot_prim), Usd.TraverseInstanceProxies())
    query = cache.GetSkelQuery(UsdSkel.Skeleton(skeleton_prim))
    joint_names = list(query.GetJointOrder())
    skel_xforms = query.ComputeJointSkelTransforms(tc)
    skel_to_world = UsdGeom.XformCache(tc).GetLocalToWorldTransform(skeleton_prim)

    pts = np.zeros((len(joint_names), 3), dtype=np.float64)
    for i, xm in enumerate(skel_xforms):
        wm = xm * skel_to_world
        tr = wm.ExtractTranslation()
        pts[i] = [float(tr[0]), float(tr[1]), float(tr[2])]
    return joint_names, pts


def parse_instance_segmentation(seg_data: Any) -> Tuple[np.ndarray, Dict[int, str]]:
    """Normalise Replicator instance_segmentation (colorize=False) output to (id_img, id_to_prim)."""
    if isinstance(seg_data, dict):
        img = np.asarray(seg_data["data"], dtype=np.int32)
        raw_info = seg_data.get("info", {})
        id_to_labels = raw_info.get("idToLabels", {})
    else:
        img = np.asarray(seg_data, dtype=np.int32)
        id_to_labels = {}

    if img.ndim == 3:
        img = img[..., 0]
    id_map: Dict[int, str] = {}
    for k, v in id_to_labels.items():
        try:
            ik = int(k)
        except Exception:
            continue
        if isinstance(v, dict):
            id_map[ik] = str(v.get("primPath", v.get("class", str(v))))
        else:
            id_map[ik] = str(v)
    return img, id_map
