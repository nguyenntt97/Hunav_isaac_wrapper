#!/usr/bin/env python3
"""Step 0 Part G: Full P8 evaluation of the flat-terrain Go2 checkpoint.

Evaluates the flat-terrain Unitree Go2 locomotion checkpoint from
``src/config/policies/go2/`` (copied at run time, never modified) via
``fb2_isaac.backends.robot_go2.Go2RobotBackend`` in Isaac Sim 6.2 at 200 Hz
physics / 50 Hz policy / ``[7, 7, 6]`` render cadence (no 240 Hz re-run).

Two-stage camera mount calibration:
  1. Settle standing (record standing base height) and run ``straight_0p5``
     to measure mean walking base height ``h_walk``.
  2. Set mounted D435i camera local Z offset on the base link to
     ``0.43 - h_walk`` (walking camera height = 0.43 m AGL), verify standing
     camera height, then run all 10 P8 commands with that mount.

Commands:
  - straight 0.3 / 0.5 / 0.8 m/s
  - yaw +0.6 / -0.6 rad/s
  - strafe +0.3 / -0.3 m/s
  - sudden stop 0.8 -> 0 m/s
  - combined walk + turn (vx 0.5 m/s, wz +0.4 rad/s)
  - wall contact at 0.3 m/s into a Mesh wall at x = 6.5 m

Optional (config only, absent in probe_step0_g.yaml = part G behaviour):
  - ``pass_criteria.max_four_feet_contact_fraction``: records which feet touch
    the floor at every physics step and extends check 1 (in-place yaw) with
    "all four feet in contact on less than this fraction of the steady-state
    physics steps", no fall and no body-floor contact in both yaw trials.
  - ``robot.policy_name``: policy label written to the JSON.

Outputs:
  - ``<out>/p8_go2_hunav.json`` (all metrics, pass/fail checks, true render
    timestamps, per-frame displacement, unwrapped heading change, contact pairs)
  - ``<out>/videos/200hz_<trial>_{mounted,external}.{mp4|avi}``
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
for _p in (_REPO_ROOT, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fb2_isaac.backends.robot_go2 import GO2_PHYSX_JOINT_NAMES, Go2RobotBackend  # noqa: E402
from go2_metrics import (  # noqa: E402
    build_render_schedule,
    compute_joint_metrics,
    compute_steady_metrics,
    compute_stepping_metrics,
    compute_sudden_stop_metrics,
)


def _parse_args() -> argparse.Namespace:
    default_cfg = os.path.abspath(
        os.path.join(_THIS_DIR, "..", "..", "configs", "probe_step0_g.yaml")
    )
    p = argparse.ArgumentParser(
        description="Step 0 Part G: Full P8 evaluation of the flat-terrain Go2 checkpoint."
    )
    p.add_argument("--config", default=default_cfg, help="Path to probe_step0_g.yaml")
    p.add_argument(
        "--out",
        default=os.path.expanduser("~/output/isaac_step0_probe/g"),
        help="Output directory for p8_go2_hunav.json and videos/",
    )
    p.add_argument(
        "--skip-videos",
        action="store_true",
        help="Skip writing videos (telemetry still collected at render cadence).",
    )
    p.add_argument(
        "--log-joints",
        action="store_true",
        help="Opt-in: log 12 joint angles/velocities and 4 foot contact forces per physics step.",
    )
    p.add_argument(
        "--friction-combine-mode",
        default=None,
        choices=("average", "min", "multiply", "max"),
        help="Opt-in override for floor physics material friction/restitution combine mode.",
    )
    return p.parse_args()


class _VideoWriter:
    """Best-effort video writer: imageio(mp4) -> cv2(mp4v) -> ffmpeg(mp4) -> cv2(MJPG avi)."""

    def __init__(self, path: str, width: int, height: int, fps: int = 30) -> None:
        self.requested_path = path
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.backend = "none"
        self._writer: Any = None
        self._proc: Optional[subprocess.Popen] = None
        self._frame_count = 0
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._open()

    def _open(self) -> None:
        try:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(self.path, fps=self.fps, codec="libx264")
            self.backend = "imageio"
            return
        except Exception:
            self._writer = None

        try:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            w = cv2.VideoWriter(self.path, fourcc, float(self.fps), (self.width, self.height))
            if w.isOpened():
                self._writer = w
                self.backend = "cv2_mp4v"
                return
        except Exception:
            self._writer = None

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                self.path,
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.backend = "ffmpeg"
            return

        try:
            import cv2

            avi_path = os.path.splitext(self.requested_path)[0] + ".avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            w = cv2.VideoWriter(avi_path, fourcc, float(self.fps), (self.width, self.height))
            if w.isOpened():
                self.path = avi_path
                self._writer = w
                self.backend = "cv2_mjpg_avi"
                return
        except Exception:
            self._writer = None

    def write(self, rgb_u8: np.ndarray) -> None:
        frame = np.ascontiguousarray(rgb_u8[..., :3], dtype=np.uint8)
        if self.backend == "imageio" and self._writer is not None:
            self._writer.append_data(frame)
        elif self.backend in ("cv2_mp4v", "cv2_mjpg_avi") and self._writer is not None:
            self._writer.write(frame[..., ::-1])
        elif self.backend == "ffmpeg" and self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(frame.tobytes())
        self._frame_count += 1

    def close(self) -> Dict[str, Any]:
        try:
            if self.backend == "imageio" and self._writer is not None:
                self._writer.close()
            elif self.backend in ("cv2_mp4v", "cv2_mjpg_avi") and self._writer is not None:
                self._writer.release()
            elif self.backend == "ffmpeg" and self._proc is not None:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
        except Exception:
            pass
        return {
            "path": self.path,
            "backend": self.backend,
            "frames": self._frame_count,
            "exists": os.path.isfile(self.path),
            "size_bytes": os.path.getsize(self.path) if os.path.isfile(self.path) else 0,
        }


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return np.asarray(arr)


def _create_flat_mesh_floor(stage: Any, cfg: Dict[str, Any]) -> str:
    """Create a solid UsdGeom.Mesh slab whose flat top surface lies at z = floor_z_m."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade, Vt

    s = float(cfg["floor_size_m"]) * 0.5
    z1 = float(cfg["floor_z_m"])
    z0 = z1 - 0.5
    prim_path = "/World/Floor"
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    pts = [
        Gf.Vec3f(-s, -s, z0),
        Gf.Vec3f(s, -s, z0),
        Gf.Vec3f(s, s, z0),
        Gf.Vec3f(-s, s, z0),
        Gf.Vec3f(-s, -s, z1),
        Gf.Vec3f(s, -s, z1),
        Gf.Vec3f(s, s, z1),
        Gf.Vec3f(-s, s, z1),
    ]
    faces = [
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 1, 5, 4,
        1, 2, 6, 5,
        2, 3, 7, 6,
        3, 0, 4, 7,
    ]
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-s, -s, z0), Gf.Vec3f(s, s, z1)]))
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.45, 0.46, 0.48)]))

    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
    PhysxSchema.PhysxCollisionAPI.Apply(prim)

    mat_path = "/World/Looks/FloorPhysicsMaterial"
    mat = UsdShade.Material.Define(stage, mat_path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr().Set(float(cfg["floor_static_friction"]))
    pmat.CreateDynamicFrictionAttr().Set(float(cfg["floor_dynamic_friction"]))
    pmat.CreateRestitutionAttr().Set(float(cfg["floor_restitution"]))
    f_combine = cfg.get("floor_friction_combine_mode")
    r_combine = cfg.get("floor_restitution_combine_mode", f_combine)
    if f_combine is not None or r_combine is not None:
        px_mat = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        if f_combine is not None:
            px_mat.CreateFrictionCombineModeAttr().Set(str(f_combine))
        if r_combine is not None:
            px_mat.CreateRestitutionCombineModeAttr().Set(str(r_combine))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat,
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics",
    )
    return prim_path


def _create_mesh_wall(stage: Any, wall_cfg: Dict[str, Any]) -> str:
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    x0 = float(wall_cfg["x_m"])
    thick = float(wall_cfg["thickness_m"])
    half_y = float(wall_cfg["length_m"]) * 0.5
    yc = float(wall_cfg.get("y_center_m", 0.0))
    h = float(wall_cfg["height_m"])

    x1 = x0 + thick
    y0, y1 = yc - half_y, yc + half_y
    z0, z1 = 0.0, h

    pts = [
        Gf.Vec3f(x0, y0, z0),
        Gf.Vec3f(x1, y0, z0),
        Gf.Vec3f(x1, y1, z0),
        Gf.Vec3f(x0, y1, z0),
        Gf.Vec3f(x0, y0, z1),
        Gf.Vec3f(x1, y0, z1),
        Gf.Vec3f(x1, y1, z1),
        Gf.Vec3f(x0, y1, z1),
    ]
    faces = [
        0, 3, 2, 1,
        4, 5, 6, 7,
        0, 4, 7, 3,
        1, 2, 6, 5,
        0, 1, 5, 4,
        3, 7, 6, 2,
    ]

    prim_path = "/World/Wall"
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(Vt.Vec3fArray(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y1, z1)]))
    mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.75, 0.35, 0.25)]))

    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("none")
    PhysxSchema.PhysxCollisionAPI.Apply(prim)
    return prim_path


def _create_lights(stage: Any, light_cfg: Dict[str, Any]) -> None:
    from pxr import Gf, UsdGeom, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr().Set(float(light_cfg["dome_intensity"]))

    distant = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    distant.CreateIntensityAttr().Set(float(light_cfg["distant_intensity"]))
    xf = UsdGeom.Xformable(distant.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 20.0, 30.0))


def _define_external_camera(stage: Any) -> str:
    from pxr import Gf, UsdGeom

    cam_path = "/World/ExternalCam"
    cam = UsdGeom.Camera.Define(stage, cam_path)
    cam.CreateFocalLengthAttr().Set(20.0)
    cam.CreateHorizontalApertureAttr().Set(20.955)
    cam.CreateVerticalApertureAttr().Set(20.955 * 480.0 / 640.0)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
    return cam_path


def _update_external_camera(
    stage: Any,
    cam_path: str,
    robot_pos: Sequence[float],
    offset_m: Sequence[float],
    lookat_z_offset_m: float,
) -> None:
    from pxr import Gf, UsdGeom

    eye = Gf.Vec3d(
        float(robot_pos[0]) + float(offset_m[0]),
        float(robot_pos[1]) + float(offset_m[1]),
        float(offset_m[2]),
    )
    target = Gf.Vec3d(
        float(robot_pos[0]),
        float(robot_pos[1]),
        float(lookat_z_offset_m),
    )
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0))
    prim = stage.GetPrimAtPath(cam_path)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view.GetInverse())


def _is_body_link(prim_path: str) -> bool:
    name = prim_path.rsplit("/", 1)[-1].lower()
    return name in ("base", "trunk", "head_upper", "head_lower")


def _collect_robot_rigid_body_paths(stage: Any, root_path: str) -> List[str]:
    """Return all descendant prim paths under ``root_path`` with RigidBodyAPI."""
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsValid():
        return []
    return [
        str(p.GetPath())
        for p in Usd.PrimRange(root)
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]


def _compute_heading_metrics(
    samples: List[Dict[str, Any]],
    steady_after_s: float,
    steady_end_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute unwrapped total and steady-window heading change [deg] and XY drift."""
    if not samples:
        return {
            "total_heading_change_deg": 0.0,
            "abs_total_heading_change_deg": 0.0,
            "steady_heading_change_deg": 0.0,
            "max_xy_drift_from_start_m": 0.0,
        }
    t_arr = np.array([float(s["t"]) for s in samples], dtype=np.float64)
    yaw_rad = np.deg2rad(np.array([float(s["base_rpy_deg"][2]) for s in samples], dtype=np.float64))
    yaw_unwrapped_deg = np.rad2deg(np.unwrap(yaw_rad))
    total_dh = float(yaw_unwrapped_deg[-1] - yaw_unwrapped_deg[0])

    mask = t_arr >= float(steady_after_s)
    if steady_end_s is not None:
        mask &= t_arr <= float(steady_end_s)
    idx = np.nonzero(mask)[0]
    if idx.size >= 2:
        steady_dh = float(yaw_unwrapped_deg[idx[-1]] - yaw_unwrapped_deg[idx[0]])
    else:
        steady_dh = 0.0

    p0 = np.array(samples[0]["base_pos"][:2], dtype=np.float64)
    xy = np.array([s["base_pos"][:2] for s in samples], dtype=np.float64)
    max_drift = float(np.max(np.linalg.norm(xy - p0[None, :], axis=1)))

    return {
        "total_heading_change_deg": total_dh,
        "abs_total_heading_change_deg": abs(total_dh),
        "steady_heading_change_deg": steady_dh,
        "max_xy_drift_from_start_m": max_drift,
    }


def _compute_frame_displacement_metrics(
    samples: List[Dict[str, Any]],
    thresh_m: float = 0.05,
) -> Dict[str, Any]:
    """Compute consecutive rendered-frame base displacement (3D and XY) metrics."""
    rendered = [s for s in samples if s.get("rendered", False)]
    if len(rendered) < 2:
        return {
            "n_rendered_frames": len(rendered),
            "n_frame_intervals": 0,
            "max_frame_disp_3d_m": 0.0,
            "max_frame_disp_xy_m": 0.0,
            "mean_frame_disp_3d_m": 0.0,
            "p95_frame_disp_3d_m": 0.0,
            "frames_gt_thresh_3d": 0,
            "frames_gt_thresh_xy": 0,
            "thresh_m": float(thresh_m),
        }
    pos3 = np.array([s["base_pos"] for s in rendered], dtype=np.float64)
    d3 = np.linalg.norm(np.diff(pos3, axis=0), axis=1)
    dxy = np.linalg.norm(np.diff(pos3[:, :2], axis=0), axis=1)
    return {
        "n_rendered_frames": len(rendered),
        "n_frame_intervals": int(d3.size),
        "max_frame_disp_3d_m": float(np.max(d3)),
        "max_frame_disp_xy_m": float(np.max(dxy)),
        "mean_frame_disp_3d_m": float(np.mean(d3)),
        "p95_frame_disp_3d_m": float(np.percentile(d3, 95)),
        "frames_gt_thresh_3d": int(np.sum(d3 > float(thresh_m))),
        "frames_gt_thresh_xy": int(np.sum(dxy > float(thresh_m))),
        "thresh_m": float(thresh_m),
    }


def _compute_feet_contact_metrics(
    samples: List[Dict[str, Any]],
    feet_order: Sequence[str],
    steady_after_s: float,
    steady_end_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Share of physics steps / rendered frames with all four feet on the floor (opt-in metric)."""

    def _stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            return {"n": 0, "four_feet_fraction": None, "per_foot_contact_fraction": None}
        c = np.array([r["feet_contact"] for r in rows], dtype=bool)
        return {
            "n": int(c.shape[0]),
            "four_feet_fraction": float(np.mean(c.all(axis=1))),
            "per_foot_contact_fraction": {f: float(v) for f, v in zip(feet_order, c.mean(axis=0))},
        }

    steady = [
        s
        for s in samples
        if s["t"] >= float(steady_after_s) and (steady_end_s is None or s["t"] <= float(steady_end_s))
    ]
    return {
        "feet_order": list(feet_order),
        "steady_physics_steps": _stats(steady),
        "steady_rendered_frames": _stats([s for s in steady if s.get("rendered", False)]),
        "all_physics_steps": _stats(samples),
        # one character per physics step and foot (1 = in contact), e.g. "1111 0110 ..."
        "contact_pattern": " ".join("".join("1" if v else "0" for v in s["feet_contact"]) for s in samples),
    }


def _tracking_pct(measured: Optional[float], commanded: float) -> Optional[float]:
    if measured is None or abs(commanded) < 1e-9:
        return None
    # Signed ratio along the commanded direction (100% = exact match)
    return float(measured / commanded * 100.0)


def _compact_rendered_trace(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep compact per-rendered-frame telemetry for downstream plotting."""
    out: List[Dict[str, Any]] = []
    for s in samples:
        if not s.get("rendered", False):
            continue
        out.append(
            {
                "t": round(float(s["t"]), 6),
                "base_pos": [round(float(v), 5) for v in s["base_pos"]],
                "base_rpy_deg": [round(float(v), 3) for v in s["base_rpy_deg"]],
                "vel_body": [round(float(v), 4) for v in s["vel_body"]],
                "ang_vel_body": [round(float(v), 4) for v in s["ang_vel_body"]],
                "cam_pos": [round(float(v), 5) for v in s["cam_pos"]],
                "cam_pitch_up_deg": round(float(s["cam_pitch_up_deg"]), 3),
                "cam_roll_deg": round(float(s["cam_roll_deg"]), 3),
            }
        )
    return out


def _evaluate_pass_fail(
    trials: Dict[str, Dict[str, Any]],
    wall_contact: Optional[Dict[str, Any]],
    criteria: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate the 5 pre-declared Part G pass / fail criteria."""
    min_yaw_pct = float(criteria["min_yaw_tracking_ratio"]) * 100.0
    min_yaw_deg = float(criteria["min_yaw_heading_change_deg"])
    min_walk_z = float(criteria["min_walking_base_height_m"])
    max_s03_bf = int(criteria["straight_0p3_max_body_floor_contacts"])
    min_comb_pct = float(criteria.get("min_combined_component_tracking_ratio", 0.50)) * 100.0

    # Check 1: in-place yaw >= 80% of +-0.6 rad/s AND total heading change >= 90 deg
    yp = trials.get("yaw_pos_0p6", {})
    yn = trials.get("yaw_neg_0p6", {})
    yp_pct = _tracking_pct(yp.get("wz_body_radps", {}).get("mean"), 0.6)
    yn_pct = _tracking_pct(yn.get("wz_body_radps", {}).get("mean"), -0.6)
    yp_dh = yp.get("heading", {}).get("total_heading_change_deg")
    yn_dh = yn.get("heading", {}).get("total_heading_change_deg")
    c1_pass = (
        yp_pct is not None
        and yn_pct is not None
        and yp_dh is not None
        and yn_dh is not None
        and yp_pct >= min_yaw_pct
        and yn_pct >= min_yaw_pct
        and yp_dh >= min_yaw_deg
        and (-yn_dh) >= min_yaw_deg
    )

    c1_extra: Dict[str, Any] = {}
    c1_rule = f"yaw_pos/neg >= {min_yaw_pct:.0f}% of +-0.6 rad/s AND |heading_change| >= {min_yaw_deg:.0f} deg"
    max_four = criteria.get("max_four_feet_contact_fraction")
    if max_four is not None:
        max_four = float(max_four)
        four = {
            k: t.get("feet_contact", {}).get("steady_physics_steps", {}).get("four_feet_fraction")
            for k, t in (("yaw_pos", yp), ("yaw_neg", yn))
        }
        four_frames = {
            k: t.get("feet_contact", {}).get("steady_rendered_frames", {}).get("four_feet_fraction")
            for k, t in (("yaw_pos", yp), ("yaw_neg", yn))
        }
        stepping = all(v is not None and v < max_four for v in four.values())
        clean = all((not t.get("fell", True)) and int(t.get("body_floor_contacts", 1)) == 0 for t in (yp, yn))
        c1_pass = c1_pass and stepping and clean
        c1_rule += (
            f" AND four-feet-contact fraction of the steady physics steps < {max_four:.2f}"
            " AND 0 falls AND 0 body-floor contacts (both trials)"
        )
        c1_extra.update(
            {
                "four_feet_contact_fraction_steady_steps": four,
                "four_feet_contact_fraction_steady_frames": four_frames,
                "stepping_ok": stepping,
                "no_fall_no_body_floor": clean,
            }
        )

    # Opt-in G3 stepping + hip ROM clause for check 1
    min_liftoffs = criteria.get("min_foot_liftoffs")
    swing_range = criteria.get("swing_duration_range_s")
    duty_range = criteria.get("stance_duty_range")
    min_hip_rom = criteria.get("min_yaw_mean_hip_rom_deg")
    if any(x is not None for x in (min_liftoffs, swing_range, duty_range, min_hip_rom)):
        step_details: Dict[str, Any] = {}
        stepping_g3_ok = True
        hip_rom_g3_ok = True
        for label, tr in (("yaw_pos", yp), ("yaw_neg", yn)):
            sm = tr.get("stepping_metrics", {}).get("per_foot", {})
            jm = tr.get("joint_metrics", {}).get("steady", {}).get("groups", {}).get("hip", {})
            per_foot_ok: Dict[str, bool] = {}
            for fname in ("FL_foot", "FR_foot", "RL_foot", "RR_foot"):
                fd = sm.get(fname, {})
                lo = fd.get("debounced_liftoffs")
                ms = fd.get("median_swing_duration_s")
                df = fd.get("stance_duty_factor")
                f_ok = True
                if min_liftoffs is not None:
                    f_ok = f_ok and (lo is not None and int(lo) >= int(min_liftoffs))
                if swing_range is not None:
                    f_ok = f_ok and (ms is not None and float(swing_range[0]) <= float(ms) <= float(swing_range[1]))
                if duty_range is not None:
                    f_ok = f_ok and (df is not None and float(duty_range[0]) <= float(df) <= float(duty_range[1]))
                per_foot_ok[fname] = bool(f_ok)
                if not f_ok:
                    stepping_g3_ok = False
            mean_hip_rom = jm.get("mean_rom_deg")
            h_ok = True
            if min_hip_rom is not None:
                h_ok = mean_hip_rom is not None and float(mean_hip_rom) >= float(min_hip_rom)
                if not h_ok:
                    hip_rom_g3_ok = False
            step_details[label] = {
                "per_foot_ok": per_foot_ok,
                "mean_hip_rom_deg": mean_hip_rom,
                "hip_rom_ok": bool(h_ok),
            }
        clean_g3 = all((not t.get("fell", True)) and int(t.get("body_floor_contacts", 1)) == 0 for t in (yp, yn))
        c1_pass = c1_pass and stepping_g3_ok and hip_rom_g3_ok and clean_g3
        c1_rule += (
            f" AND every foot liftoffs >= {min_liftoffs}, median swing in {swing_range} s, "
            f"stance duty in {duty_range}, mean hip ROM >= {min_hip_rom} deg"
        )
        c1_extra.update(
            {
                "g3_stepping_ok": bool(stepping_g3_ok),
                "g3_hip_rom_ok": bool(hip_rom_g3_ok),
                "g3_no_fall_no_body_floor": bool(clean_g3),
                "g3_details": step_details,
            }
        )

    # Check 2: straight 0.3 m/s with 0 body-floor contacts
    s03 = trials.get("straight_0p3", {})
    s03_bf = s03.get("body_floor_contacts")
    c2_pass = s03_bf is not None and int(s03_bf) <= max_s03_bf

    # Check 3: walking base height >= 0.28 m (verify across all walking commands)
    walking_names = [
        "straight_0p3",
        "straight_0p5",
        "straight_0p8",
        "strafe_pos_0p3",
        "strafe_neg_0p3",
        "sudden_stop_0p8",
        "walk_turn_0p5_0p4",
    ]
    walk_heights = {
        k: trials[k]["base_height_m"]["mean"]
        for k in walking_names
        if k in trials and trials[k].get("base_height_m", {}).get("mean") is not None
    }
    min_observed_walk_z = min(walk_heights.values()) if walk_heights else None
    c3_pass = bool(walk_heights) and min_observed_walk_z >= min_walk_z

    # Check 4: no fall in any command (including wall contact body-floor check)
    fallen_trials = [k for k, v in trials.items() if v.get("fell", True)]
    wc_bf = int(wall_contact.get("body_floor_events", 0)) if wall_contact is not None else 0
    wc_fell = bool(wall_contact.get("fell", False)) if wall_contact is not None else True
    if wc_fell:
        fallen_trials.append("wall_contact_0p3")
    c4_pass = len(fallen_trials) == 0 and wc_bf == 0

    # Check 5: combined walk + turn follows both components (vx 0.5, wz 0.4), no fall
    wt = trials.get("walk_turn_0p5_0p4", {})
    wt_vx_pct = _tracking_pct(wt.get("vx_body_mps", {}).get("mean"), 0.5)
    wt_wz_pct = _tracking_pct(wt.get("wz_body_radps", {}).get("mean"), 0.4)
    wt_fell = bool(wt.get("fell", True))
    c5_pass = (
        (not wt_fell)
        and wt_vx_pct is not None
        and wt_wz_pct is not None
        and wt_vx_pct >= min_comb_pct
        and wt_wz_pct >= min_comb_pct
    )

    checks = {
        "check_1_inplace_yaw": {
            "pass": bool(c1_pass),
            "rule": c1_rule,
            "yaw_pos_tracking_pct": yp_pct,
            "yaw_neg_tracking_pct": yn_pct,
            "yaw_pos_heading_change_deg": yp_dh,
            "yaw_neg_heading_change_deg": yn_dh,
            **c1_extra,
        },
        "check_2_straight_0p3_zero_body_floor": {
            "pass": bool(c2_pass),
            "rule": f"straight_0p3 body_floor_contacts <= {max_s03_bf}",
            "body_floor_contacts": s03_bf,
        },
        "check_3_walking_base_height": {
            "pass": bool(c3_pass),
            "rule": f"walking base_height_mean >= {min_walk_z:.2f} m",
            "per_trial_mean_m": walk_heights,
            "min_walking_height_m": min_observed_walk_z,
        },
        "check_4_no_falls_any_command": {
            "pass": bool(c4_pass),
            "rule": "0 falls and 0 body-floor contacts across all commands",
            "fallen_trials": fallen_trials,
            "wall_contact_body_floor_events": wc_bf,
        },
        "check_5_combined_walk_turn": {
            "pass": bool(c5_pass),
            "rule": f"walk_turn (vx=0.5, wz=0.4) tracks both components (>= {min_comb_pct:.0f}%) with no fall",
            "vx_tracking_pct": wt_vx_pct,
            "wz_tracking_pct": wt_wz_pct,
            "fell": wt_fell,
            "total_heading_change_deg": wt.get("heading", {}).get("total_heading_change_deg"),
        },
    }

    # Opt-in Check 6: straight_0p5 and straight_0p8 vx tracking >= threshold
    min_str_ratio = criteria.get("min_straight_tracking_ratio")
    if min_str_ratio is not None:
        min_str_pct = float(min_str_ratio) * 100.0
        s05 = trials.get("straight_0p5", {})
        s08 = trials.get("straight_0p8", {})
        s05_pct = _tracking_pct(s05.get("vx_body_mps", {}).get("mean"), 0.5)
        s08_pct = _tracking_pct(s08.get("vx_body_mps", {}).get("mean"), 0.8)
        c6_pass = (
            s05_pct is not None
            and s08_pct is not None
            and s05_pct >= min_str_pct
            and s08_pct >= min_str_pct
        )
        checks["check_6_straight_tracking"] = {
            "pass": bool(c6_pass),
            "rule": f"straight_0p5 and straight_0p8 vx tracking >= {min_str_pct:.0f}%",
            "straight_0p5_vx_tracking_pct": s05_pct,
            "straight_0p8_vx_tracking_pct": s08_pct,
        }

    # Opt-in Check 7: anti-hacking (straight_0p5 hip RMS vel + camera pitch/roll std)
    max_hip_vel = criteria.get("max_straight_0p5_mean_hip_rms_vel_radps")
    max_pitch_std = criteria.get("max_straight_0p5_cam_pitch_std_deg")
    max_roll_std = criteria.get("max_straight_0p5_cam_roll_std_deg")
    if any(x is not None for x in (max_hip_vel, max_pitch_std, max_roll_std)):
        s05 = trials.get("straight_0p5", {})
        s05_hip_vel = (
            s05.get("joint_metrics", {})
            .get("steady", {})
            .get("groups", {})
            .get("hip", {})
            .get("mean_rms_vel_radps")
        )
        s05_pitch_std = s05.get("cam_pitch_up_deg", {}).get("std")
        s05_roll_std = s05.get("cam_roll_deg", {}).get("std")
        v_ok = True if max_hip_vel is None else (s05_hip_vel is not None and float(s05_hip_vel) <= float(max_hip_vel))
        p_ok = True if max_pitch_std is None else (s05_pitch_std is not None and float(s05_pitch_std) <= float(max_pitch_std))
        r_ok = True if max_roll_std is None else (s05_roll_std is not None and float(s05_roll_std) <= float(max_roll_std))
        checks["check_7_anti_hacking"] = {
            "pass": bool(v_ok and p_ok and r_ok),
            "rule": (
                f"straight_0p5 mean hip RMS vel <= {max_hip_vel} rad/s, "
                f"cam pitch std <= {max_pitch_std} deg, cam roll std <= {max_roll_std} deg"
            ),
            "straight_0p5_mean_hip_rms_vel_radps": s05_hip_vel,
            "straight_0p5_cam_pitch_std_deg": s05_pitch_std,
            "straight_0p5_cam_roll_std_deg": s05_roll_std,
            "hip_vel_ok": bool(v_ok),
            "cam_pitch_std_ok": bool(p_ok),
            "cam_roll_std_ok": bool(r_ok),
        }

    return {
        "overall_pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }


def main() -> int:
    args = _parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if args.friction_combine_mode is not None:
        cfg.setdefault("stage", {})["floor_friction_combine_mode"] = args.friction_combine_mode
    log_joints = bool(args.log_joints or cfg.get("logging", {}).get("log_joints", False))

    os.makedirs(args.out, exist_ok=True)
    video_dir = os.path.join(args.out, "videos")
    os.makedirs(video_dir, exist_ok=True)
    policy_runtime_dir = os.path.join(args.out, "policy_runtime")

    sim_cfg = cfg["sim"]
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": bool(sim_cfg["headless"]),
            "multi_gpu": bool(sim_cfg["multi_gpu"]),
            "active_gpu": int(sim_cfg["active_gpu"]),
            "width": int(sim_cfg["width"]),
            "height": int(sim_cfg["height"]),
        }
    )

    try:
        pip_isaacsim_ver = importlib.metadata.version("isaacsim")
    except Exception:
        pip_isaacsim_ver = None

    result: Dict[str, Any] = {
        "command": " ".join(sys.argv),
        "config_path": os.path.abspath(args.config),
        "out_dir": os.path.abspath(args.out),
        "started_unix_s": time.time(),
        "pip_isaacsim_version": pip_isaacsim_ver,
        "isaac_kit_version": None,
        "policy_and_actuators": {},
        "camera_mount": {},
        "calibration_straight_0p5": {},
        "trials_200hz": {},
        "wall_contact": None,
        "frame_displacement_summary": {},
        "pass_fail": {},
        "videos": {},
    }

    robot: Optional[Go2RobotBackend] = None

    try:
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.version import get_version
        from isaacsim.storage.native import get_assets_root_path

        result["isaac_kit_version"] = list(get_version())
        assets_root = get_assets_root_path()
        if not assets_root:
            raise RuntimeError("get_assets_root_path() returned empty/None")

        SimulationManager.set_backend("torch")
        SimulationManager.set_physics_sim_device("cuda")

        physics_hz = int(cfg["timing"]["physics_hz"])
        physics_dt = 1.0 / float(physics_hz)
        cadence = [int(c) for c in cfg["timing"]["render_cadence"]]

        world = World(
            stage_units_in_meters=1.0,
            physics_dt=physics_dt,
            rendering_dt=physics_dt,
            backend="torch",
            device="cuda",
        )
        stage = omni.usd.get_context().get_stage()
        floor_path = _create_flat_mesh_floor(stage, cfg["stage"])
        wall_path = _create_mesh_wall(stage, cfg["stage"]["wall"])
        _create_lights(stage, cfg["stage"]["lighting"])

        robot_cfg = cfg["robot"]
        cam_cfg = cfg["camera"]
        ext_cfg = cfg["external_camera"]

        policy_adapter_cfg = robot_cfg.get("policy_adapter")
        policy_source_dir = (
            os.path.join(_REPO_ROOT, robot_cfg["policy_source_rel_dir"])
            if robot_cfg.get("policy_source_rel_dir")
            else None
        )
        go2_usd_url = f"{assets_root.rstrip('/')}/{robot_cfg['usd_rel_path']}"
        spawn_pos = [float(x) for x in robot_cfg["spawn_pos"]]
        spawn_quat = [float(x) for x in robot_cfg["spawn_quat_wxyz"]]

        robot = Go2RobotBackend(
            policy_source_dir=policy_source_dir,
            runtime_dir=policy_runtime_dir,
            prim_path=robot_cfg["prim_path"],
            usd_path=go2_usd_url,
            spawn_pos=spawn_pos,
            spawn_quat_wxyz=spawn_quat,
            deinstance=bool(robot_cfg.get("deinstance", True)),
            apply_startup_materials=bool(robot_cfg.get("apply_startup_materials", True)),
            camera_cfg=cam_cfg,
            expected_sha256=robot_cfg.get("expected_policy_sha256"),
            policy_name=str(robot_cfg.get("policy_name", "go2_flat_terrain_hunav")),
            policy_adapter=policy_adapter_cfg,
        )
        robot.spawn(stage=stage)

        rb_paths = _collect_robot_rigid_body_paths(stage, robot_cfg["prim_path"])
        if not rb_paths:
            raise RuntimeError(f"No RigidBodyAPI prims found under {robot_cfg['prim_path']}")
        prefix = robot_cfg["prim_path"].rstrip("/") + "/"
        rel_names = [p[len(prefix):] for p in rb_paths if p.startswith(prefix)]
        rb_regex = f"{robot_cfg['prim_path'].rstrip('/')}/(" + "|".join(
            re.escape(name) for name in rel_names
        ) + ")"
        rp_contacts = RigidPrim(
            rb_regex,
            track_contact_forces=True,
            contact_filter_prim_paths_expr=[wall_path, floor_path],
        )

        ext_cam_path = _define_external_camera(stage)
        rp_mounted = rep.create.render_product(
            robot.mounted_cam_path, (int(cam_cfg["width"]), int(cam_cfg["height"]))
        )
        ann_mounted = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_mounted.attach(rp_mounted)

        rp_ext = rep.create.render_product(
            ext_cam_path, (int(ext_cfg["width"]), int(ext_cfg["height"]))
        )
        ann_ext = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_ext.attach(rp_ext)

        for _ in range(10):
            app.update()

        robot.register_physics_callback()

        record_feet = (
            cfg["pass_criteria"].get("max_four_feet_contact_fraction") is not None
            or log_joints
        )
        feet_order = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        joint_npz_arrays: Dict[str, np.ndarray] = {}

        def _poll_contacts(dt: float, t_now: float, state: Dict[str, Any]) -> int:
            fm = _to_numpy(rp_contacts.get_contact_force_matrix(dt=dt))
            wall_norms = np.linalg.norm(fm[:, 0, :], axis=-1)
            floor_norms = np.linalg.norm(fm[:, 1, :], axis=-1)

            body_floor_step = 0
            if record_feet:
                state["feet_contact_step"] = [False] * len(feet_order)
            if log_joints:
                state["feet_force_step"] = [0.0] * len(feet_order)
            for idx, link_path in enumerate(rp_contacts.prim_paths):
                wf = float(wall_norms[idx])
                ff = float(floor_norms[idx])
                link_name = link_path.rsplit("/", 1)[-1]
                if record_feet and link_name in feet_order:
                    fi = feet_order.index(link_name)
                    state["feet_contact_step"][fi] = ff > 0.5
                    if log_joints:
                        state["feet_force_step"][fi] = ff
                if ff > 0.5:
                    if _is_body_link(link_path):
                        state["body_floor_events"] += 1
                        body_floor_step += 1
                    else:
                        state["foot_floor_events"] += 1
                if wf > 0.5:
                    pair_key = f"{link_path} <-> {wall_path}"
                    state["wall_contact_pairs"][pair_key] = (
                        state["wall_contact_pairs"].get(pair_key, 0) + 1
                    )
                    prev_max = state["wall_max_force_N"].get(link_path, 0.0)
                    if wf > prev_max:
                        state["wall_max_force_N"][link_path] = round(wf, 3)
                    if state["first_wall_contact_s"] is None:
                        state["first_wall_contact_s"] = round(t_now, 6)
                    if len(state["wall_events"]) < 50:
                        state["wall_events"].append(
                            {
                                "t_s": round(t_now, 6),
                                "robot_prim": link_path,
                                "wall_prim": wall_path,
                                "force_N": round(wf, 3),
                            }
                        )
            return body_floor_step

        def _reset_and_settle(
            start_pos: Sequence[float],
            settle_s: float,
        ) -> Dict[str, float]:
            world.stop()
            world.set_simulation_dt(physics_dt=physics_dt, rendering_dt=physics_dt)
            robot.prepare_reset(start_pos=start_pos, start_quat_wxyz=spawn_quat)
            world.reset()
            rp_contacts.initialize()

            n_settle = int(round(settle_s * physics_hz))
            z_samples: List[float] = []
            cam_z_samples: List[float] = []
            cam_pitch_samples: List[float] = []
            cam_roll_samples: List[float] = []

            for i in range(n_settle):
                do_render = i >= (n_settle - 3)
                if do_render:
                    st_pre = robot.state()
                    _update_external_camera(
                        stage,
                        ext_cam_path,
                        st_pre["base_pos"],
                        ext_cfg["offset_m"],
                        float(ext_cfg["lookat_z_offset_m"]),
                    )
                world.step(render=do_render)
                if robot.failed:
                    raise RuntimeError(f"Policy callback failed during settle:\n{robot.error}")
                if i >= n_settle // 2:
                    st = robot.state()
                    z_samples.append(float(st["base_pos"][2]))
                    cam_z_samples.append(float(st["cam_pos"][2]))
                    cam_pitch_samples.append(float(st["cam_pitch_up_deg"]))
                    cam_roll_samples.append(float(st["cam_roll_deg"]))

            return {
                "standing_base_z_mean_m": float(np.mean(z_samples)),
                "standing_base_z_std_m": float(np.std(z_samples)),
                "standing_cam_z_mean_m": float(np.mean(cam_z_samples)),
                "standing_cam_pitch_up_mean_deg": float(np.mean(cam_pitch_samples)),
                "standing_cam_roll_mean_deg": float(np.mean(cam_roll_samples)),
            }

        def _run_trial(
            trial_name: str,
            cmd: Sequence[float],
            duration_s: float,
            start_pos: Sequence[float],
            *,
            record_video: bool = True,
            switch_to_zero_at_s: Optional[float] = None,
            stop_after_wall_contact_s: Optional[float] = None,
        ) -> Dict[str, Any]:
            settle_stats = _reset_and_settle(
                start_pos=start_pos,
                settle_s=float(cfg["commands"]["settle_s"]),
            )
            start_pos_actual = robot.state()["base_pos"].tolist()

            c_state: Dict[str, Any] = {
                "foot_floor_events": 0,
                "body_floor_events": 0,
                "first_wall_contact_s": None,
                "wall_contact_pairs": {},
                "wall_max_force_N": {},
                "wall_events": [],
            }

            schedule = build_render_schedule(physics_hz, cadence, duration_s)
            vid_key = f"200hz_{trial_name}"
            w_mounted: Optional[_VideoWriter] = None
            w_ext: Optional[_VideoWriter] = None
            if record_video and not args.skip_videos:
                if cfg["video"].get("record_mounted", True):
                    w_mounted = _VideoWriter(
                        os.path.join(video_dir, f"{vid_key}_mounted.mp4"),
                        int(cam_cfg["width"]),
                        int(cam_cfg["height"]),
                        int(cfg["video"]["fps"]),
                    )
                if cfg["video"].get("record_external", True):
                    w_ext = _VideoWriter(
                        os.path.join(video_dir, f"{vid_key}_external.mp4"),
                        int(ext_cfg["width"]),
                        int(ext_cfg["height"]),
                        int(cfg["video"]["fps"]),
                    )

            samples: List[Dict[str, Any]] = []
            render_times_s: List[float] = []
            jt_t: List[float] = []
            jt_q: List[np.ndarray] = []
            jt_qd: List[np.ndarray] = []
            jt_ff: List[List[float]] = []
            step_counter = 0

            for entry in schedule:
                substeps = int(entry["substeps"])
                for s_idx in range(substeps):
                    t_cur = step_counter * physics_dt
                    if switch_to_zero_at_s is not None and t_cur >= switch_to_zero_at_s:
                        robot.set_command(0.0, 0.0, 0.0)
                    else:
                        robot.set_command(float(cmd[0]), float(cmd[1]), float(cmd[2]))

                    is_render = s_idx == (substeps - 1)
                    if is_render:
                        st_pre = robot.state()
                        _update_external_camera(
                            stage,
                            ext_cam_path,
                            st_pre["base_pos"],
                            ext_cfg["offset_m"],
                            float(ext_cfg["lookat_z_offset_m"]),
                        )
                    world.step(render=is_render)
                    if robot.failed:
                        raise RuntimeError(
                            f"Policy callback failed in {trial_name}:\n{robot.error}"
                        )
                    step_counter += 1
                    t_now = round(step_counter * physics_dt, 9)

                    body_floor_step = _poll_contacts(physics_dt, t_now, c_state)
                    st = robot.state()

                    samples.append(
                        {
                            "step": step_counter,
                            "t": t_now,
                            "rendered": is_render,
                            "base_pos": st["base_pos"].tolist(),
                            "base_quat_wxyz": st["base_quat_wxyz"].tolist(),
                            "base_rpy_deg": [float(v) for v in st["base_rpy_deg"]],
                            "vel_body": st["vel_body"].tolist(),
                            "ang_vel_body": st["ang_vel_body"].tolist(),
                            "cam_pos": st["cam_pos"].tolist(),
                            "cam_pitch_up_deg": float(st["cam_pitch_up_deg"]),
                            "cam_roll_deg": float(st["cam_roll_deg"]),
                            "body_floor_contacts": body_floor_step,
                        }
                    )
                    if record_feet:
                        samples[-1]["feet_contact"] = list(c_state["feet_contact_step"])
                    if log_joints:
                        js = robot.joint_state()
                        jt_t.append(t_now)
                        jt_q.append(js["joint_pos_rad"])
                        jt_qd.append(js["joint_vel_radps"])
                        jt_ff.append(list(c_state["feet_force_step"]))

                    if is_render:
                        render_times_s.append(t_now)
                        if w_mounted is not None:
                            rgb_m = _to_numpy(ann_mounted.get_data())
                            if rgb_m.ndim == 3 and rgb_m.shape[0] > 0:
                                w_mounted.write(rgb_m)
                        if w_ext is not None:
                            rgb_e = _to_numpy(ann_ext.get_data())
                            if rgb_e.ndim == 3 and rgb_e.shape[0] > 0:
                                w_ext.write(rgb_e)

                if (
                    stop_after_wall_contact_s is not None
                    and c_state["first_wall_contact_s"] is not None
                    and (step_counter * physics_dt - c_state["first_wall_contact_s"])
                    >= stop_after_wall_contact_s
                ):
                    break

            if record_video:
                vid_info: Dict[str, Any] = {}
                if w_mounted is not None:
                    vid_info["mounted"] = w_mounted.close()
                if w_ext is not None:
                    vid_info["external"] = w_ext.close()
                result["videos"][vid_key] = vid_info

            out_trial: Dict[str, Any] = {
                "settle_stats": settle_stats,
                "physics_hz": physics_hz,
                "policy_decimation": robot.decimation,
                "effective_policy_hz": float(physics_hz) / float(robot.decimation),
                "cadence": list(cadence),
                "start_pos_actual": start_pos_actual,
                "n_rendered_frames": len(render_times_s),
                "render_times_s": render_times_s,
                "samples": samples,
                "contacts": {
                    "foot_floor_events_filtered": c_state["foot_floor_events"],
                    "body_floor_events": c_state["body_floor_events"],
                    "first_wall_contact_s": c_state["first_wall_contact_s"],
                    "wall_contact_pairs": c_state["wall_contact_pairs"],
                    "wall_max_force_N": c_state["wall_max_force_N"],
                    "wall_events_sample": c_state["wall_events"][:30],
                },
            }
            if log_joints:
                out_trial["joint_trace"] = {
                    "t": np.asarray(jt_t, dtype=np.float64),
                    "q": np.asarray(jt_q, dtype=np.float32),
                    "qd": np.asarray(jt_qd, dtype=np.float32),
                    "foot_forces_n": np.asarray(jt_ff, dtype=np.float32),
                }
            return out_trial

        # =====================================================================
        # Phase 1: Measure walking base height h_walk on straight 0.5 m/s and
        # set mounted camera offset on base to (0.43 - h_walk).
        # =====================================================================
        cal_cfg = cfg["commands"]["calibration_trial"]
        print(
            f"[p8_go2_hunav] Phase 1: Calibrating walking base height on {cal_cfg['name']} "
            f"cmd={cal_cfg['cmd']} ...",
            flush=True,
        )
        raw_cal = _run_trial(
            trial_name=cal_cfg["name"],
            cmd=cal_cfg["cmd"],
            duration_s=float(cal_cfg["duration_s"]),
            start_pos=spawn_pos,
            record_video=False,
        )
        crit = cfg["pass_criteria"]
        cal_metrics = compute_steady_metrics(
            samples=raw_cal["samples"],
            cmd=cal_cfg["cmd"],
            steady_after_s=float(cal_cfg["steady_after_s"]),
            min_base_z_m=float(crit["min_base_z_fall_m"]),
            max_tilt_deg=float(crit["max_tilt_fall_deg"]),
        )
        h_walk = float(cal_metrics["base_height_m"]["mean"])
        h_stand_pre = float(raw_cal["settle_stats"]["standing_base_z_mean_m"])
        target_walk_cam_z = float(cam_cfg["target_walking_height_m"])
        mount_z_offset = target_walk_cam_z - h_walk

        robot.set_camera_mount_z(mount_z_offset, stage=stage)
        stand_verify = _reset_and_settle(
            start_pos=spawn_pos,
            settle_s=float(cfg["commands"]["settle_s"]),
        )

        result["policy_and_actuators"] = robot.actuator_diagnostics()
        result["policy_and_actuators"]["contact_api_used"] = (
            "isaacsim.core.prims.RigidPrim(track_contact_forces=True, "
            f"contact_filter_prim_paths_expr=[{wall_path!r}, {floor_path!r}])"
        )
        result["policy_and_actuators"]["contact_tracked_links"] = list(rp_contacts.prim_paths)
        if cfg["stage"].get("floor_friction_combine_mode") is not None:
            result["policy_and_actuators"]["floor_friction_combine_mode"] = str(
                cfg["stage"]["floor_friction_combine_mode"]
            )
            result["policy_and_actuators"]["floor_restitution_combine_mode"] = str(
                cfg["stage"].get(
                    "floor_restitution_combine_mode",
                    cfg["stage"]["floor_friction_combine_mode"],
                )
            )

        result["calibration_straight_0p5"] = {
            "standing_base_z_mean_m": h_stand_pre,
            "walking_base_z_mean_m": h_walk,
            "walking_base_z_std_m": float(cal_metrics["base_height_m"]["std"]),
            "walking_base_z_ptp_m": float(cal_metrics["base_height_m"]["ptp"]),
            "vx_body_mean_mps": float(cal_metrics["vx_body_mps"]["mean"]),
            "body_floor_contacts": int(cal_metrics["body_floor_contacts"]),
            "fell": bool(cal_metrics["fell"]),
        }
        result["camera_mount"] = {
            "base_prim_path": robot.base_prim_path,
            "mounted_cam_path": robot.mounted_cam_path,
            "mount_x_m": float(cam_cfg["mount_x_m"]),
            "mount_y_m": float(cam_cfg.get("mount_y_m", 0.0)),
            "pitch_up_deg": float(cam_cfg["pitch_up_deg"]),
            "roll_deg": float(cam_cfg.get("roll_deg", 0.0)),
            "target_walking_cam_z_m": target_walk_cam_z,
            "measured_walking_base_z_m": h_walk,
            "calibrated_mount_z_on_base_m": mount_z_offset,
            "verified_standing_base_z_m": stand_verify["standing_base_z_mean_m"],
            "verified_standing_cam_z_m": stand_verify["standing_cam_z_mean_m"],
            "verified_standing_cam_pitch_up_deg": stand_verify["standing_cam_pitch_up_mean_deg"],
            "verified_standing_cam_roll_deg": stand_verify["standing_cam_roll_mean_deg"],
        }
        print(
            f"[p8_go2_hunav] Actuator mode={result['policy_and_actuators']['actuator_mode']} | "
            f"h_stand={stand_verify['standing_base_z_mean_m']:.4f} m, h_walk={h_walk:.4f} m -> "
            f"mount_z={mount_z_offset:.4f} m | standing cam_z={stand_verify['standing_cam_z_mean_m']:.4f} m, "
            f"pitch={stand_verify['standing_cam_pitch_up_mean_deg']:.2f} deg, "
            f"roll={stand_verify['standing_cam_roll_mean_deg']:.2f} deg",
            flush=True,
        )

        # =====================================================================
        # Phase 2: Full P8 evaluation (all 9 locomotion commands + wall contact)
        # =====================================================================
        disp_thresh = float(crit["frame_disp_alert_m"])
        all_max_disp_3d = 0.0
        all_max_disp_xy = 0.0
        all_frames_gt_5cm_3d = 0
        all_frames_gt_5cm_xy = 0
        per_trial_disp: Dict[str, Any] = {}

        for trial in cfg["commands"]["trials_200hz"]:
            tname = trial["name"]
            ttype = trial["type"]
            cmd = trial["cmd"]
            print(f"[p8_go2_hunav] Running 200 Hz trial '{tname}' cmd={cmd} ...", flush=True)

            if ttype == "sudden_stop":
                total_dur = float(trial["cruise_s"]) + float(trial["stop_s"])
                raw = _run_trial(
                    trial_name=tname,
                    cmd=cmd,
                    duration_s=total_dur,
                    start_pos=spawn_pos,
                    record_video=True,
                    switch_to_zero_at_s=float(trial["cruise_s"]),
                )
                metrics = compute_sudden_stop_metrics(
                    samples=raw["samples"],
                    cmd=cmd,
                    cruise_s=float(trial["cruise_s"]),
                    steady_after_s=float(trial["steady_after_s"]),
                    stop_vel_thresh_mps=float(trial["stop_vel_thresh_mps"]),
                    stop_sustain_s=float(trial["stop_sustain_s"]),
                    min_base_z_m=float(crit["min_base_z_fall_m"]),
                    max_tilt_deg=float(crit["max_tilt_fall_deg"]),
                )
                heading = _compute_heading_metrics(
                    raw["samples"],
                    steady_after_s=float(trial["steady_after_s"]),
                    steady_end_s=float(trial["cruise_s"]),
                )
            else:
                raw = _run_trial(
                    trial_name=tname,
                    cmd=cmd,
                    duration_s=float(trial["duration_s"]),
                    start_pos=spawn_pos,
                    record_video=True,
                )
                metrics = compute_steady_metrics(
                    samples=raw["samples"],
                    cmd=cmd,
                    steady_after_s=float(trial["steady_after_s"]),
                    min_base_z_m=float(crit["min_base_z_fall_m"]),
                    max_tilt_deg=float(crit["max_tilt_fall_deg"]),
                )
                heading = _compute_heading_metrics(
                    raw["samples"],
                    steady_after_s=float(trial["steady_after_s"]),
                )

            fdisp = _compute_frame_displacement_metrics(raw["samples"], thresh_m=disp_thresh)
            all_max_disp_3d = max(all_max_disp_3d, fdisp["max_frame_disp_3d_m"])
            all_max_disp_xy = max(all_max_disp_xy, fdisp["max_frame_disp_xy_m"])
            all_frames_gt_5cm_3d += fdisp["frames_gt_thresh_3d"]
            all_frames_gt_5cm_xy += fdisp["frames_gt_thresh_xy"]
            per_trial_disp[tname] = fdisp

            metrics["tracking_pct"] = {
                "vx": _tracking_pct(metrics["vx_body_mps"]["mean"], float(cmd[0])),
                "vy": _tracking_pct(metrics["vy_body_mps"]["mean"], float(cmd[1])),
                "wz": _tracking_pct(metrics["wz_body_radps"]["mean"], float(cmd[2])),
            }
            metrics["heading"] = heading
            if record_feet:
                metrics["feet_contact"] = _compute_feet_contact_metrics(
                    raw["samples"],
                    feet_order,
                    steady_after_s=float(trial["steady_after_s"]),
                    steady_end_s=float(trial["cruise_s"]) if ttype == "sudden_stop" else None,
                )
            if log_joints and "joint_trace" in raw:
                jt = raw["joint_trace"]
                steady_end = float(trial["cruise_s"]) if ttype == "sudden_stop" else None
                metrics["joint_metrics"] = compute_joint_metrics(
                    t_s=jt["t"],
                    q_rad=jt["q"],
                    qd_radps=jt["qd"],
                    joint_names=GO2_PHYSX_JOINT_NAMES,
                    steady_after_s=float(trial["steady_after_s"]),
                    steady_end_s=steady_end,
                )
                metrics["stepping_metrics"] = compute_stepping_metrics(
                    t_s=jt["t"],
                    foot_forces_n=jt["foot_forces_n"],
                    feet_order=feet_order,
                    steady_after_s=float(trial["steady_after_s"]),
                    steady_end_s=steady_end,
                    contact_force_thresh_n=0.5,
                    debounce_min_steps=8,
                    physics_dt=physics_dt,
                )
                joint_npz_arrays[f"{tname}__t"] = jt["t"]
                joint_npz_arrays[f"{tname}__q"] = jt["q"]
                joint_npz_arrays[f"{tname}__qd"] = jt["qd"]
                joint_npz_arrays[f"{tname}__foot_forces_n"] = jt["foot_forces_n"]
            metrics["frame_displacement"] = fdisp
            metrics["settle_stats"] = raw["settle_stats"]
            metrics["physics_hz"] = raw["physics_hz"]
            metrics["policy_decimation"] = raw["policy_decimation"]
            metrics["effective_policy_hz"] = raw["effective_policy_hz"]
            metrics["cadence"] = raw["cadence"]
            metrics["start_pos_actual"] = raw["start_pos_actual"]
            metrics["n_rendered_frames"] = raw["n_rendered_frames"]
            metrics["render_times_s"] = raw["render_times_s"]
            metrics["contacts"] = raw["contacts"]
            metrics["rendered_trace"] = _compact_rendered_trace(raw["samples"])
            result["trials_200hz"][tname] = metrics

            print(
                f"[p8_go2_hunav] 200Hz {tname}: "
                f"vx={metrics['vx_body_mps']['mean']:+.3f} "
                f"vy={metrics['vy_body_mps']['mean']:+.3f} "
                f"wz={metrics['wz_body_radps']['mean']:+.3f} "
                f"z={metrics['base_height_m']['mean']:.3f} "
                f"cam_z={metrics['cam_height_m']['mean']:.3f} "
                f"dYaw={heading['total_heading_change_deg']:+.1f}deg "
                f"max_df={fdisp['max_frame_disp_3d_m']*100:.2f}cm(>5cm:{fdisp['frames_gt_thresh_3d']}) "
                f"bf={metrics['body_floor_contacts']} fell={metrics['fell']}",
                flush=True,
            )

        # Wall contact trial at 0.3 m/s
        wc = cfg["commands"]["wall_contact"]
        print(
            f"[p8_go2_hunav] Running wall-contact trial '{wc['name']}' from {wc['start_pos']} "
            f"toward wall at x={cfg['stage']['wall']['x_m']} m ...",
            flush=True,
        )
        raw_wc = _run_trial(
            trial_name=wc["name"],
            cmd=wc["cmd"],
            duration_s=float(wc["max_duration_s"]),
            start_pos=wc["start_pos"],
            record_video=True,
            stop_after_wall_contact_s=float(wc["post_contact_s"]),
        )
        wc_samples = raw_wc["samples"]
        wc_z = np.array([s["base_pos"][2] for s in wc_samples], dtype=np.float64)
        wc_roll = np.array([abs(s["base_rpy_deg"][0]) for s in wc_samples], dtype=np.float64)
        wc_pitch = np.array([abs(s["base_rpy_deg"][1]) for s in wc_samples], dtype=np.float64)
        wc_bf = int(raw_wc["contacts"]["body_floor_events"])
        wc_fall_reasons: List[str] = []
        if wc_bf > 0:
            wc_fall_reasons.append(f"body_floor(n={wc_bf})")
        if float(np.min(wc_z)) < float(crit["min_base_z_fall_m"]):
            wc_fall_reasons.append(f"base_z_min={float(np.min(wc_z)):.3f}")
        if max(float(np.max(wc_roll)), float(np.max(wc_pitch))) > float(crit["max_tilt_fall_deg"]):
            wc_fall_reasons.append(
                f"tilt(roll={float(np.max(wc_roll)):.1f},pitch={float(np.max(wc_pitch)):.1f})"
            )

        wc_fdisp = _compute_frame_displacement_metrics(wc_samples, thresh_m=disp_thresh)
        wc_heading = _compute_heading_metrics(wc_samples, steady_after_s=1.0)
        all_max_disp_3d = max(all_max_disp_3d, wc_fdisp["max_frame_disp_3d_m"])
        all_max_disp_xy = max(all_max_disp_xy, wc_fdisp["max_frame_disp_xy_m"])
        all_frames_gt_5cm_3d += wc_fdisp["frames_gt_thresh_3d"]
        all_frames_gt_5cm_xy += wc_fdisp["frames_gt_thresh_xy"]
        per_trial_disp[wc["name"]] = wc_fdisp

        # Pre-contact steady-state metrics (t in [1.5, first_contact])
        first_ct = raw_wc["contacts"]["first_wall_contact_s"]
        wc_pre = [s for s in wc_samples if s["t"] >= 1.5 and (first_ct is None or s["t"] < first_ct)]
        wc_pre_vx = float(np.mean([s["vel_body"][0] for s in wc_pre])) if wc_pre else None
        wc_pre_z = float(np.mean([s["base_pos"][2] for s in wc_pre])) if wc_pre else None
        wc_pre_cam_z = float(np.mean([s["cam_pos"][2] for s in wc_pre])) if wc_pre else None

        result["wall_contact"] = {
            "start_pos_requested": wc["start_pos"],
            "start_pos_actual": raw_wc["start_pos_actual"],
            "wall_x_m": float(cfg["stage"]["wall"]["x_m"]),
            "cmd": wc["cmd"],
            "final_base_pos": wc_samples[-1]["base_pos"] if wc_samples else None,
            "pre_contact_vx_mean_mps": wc_pre_vx,
            "pre_contact_base_z_mean_m": wc_pre_z,
            "pre_contact_cam_z_mean_m": wc_pre_cam_z,
            "base_height_min_m": float(np.min(wc_z)),
            "base_height_mean_m": float(np.mean(wc_z)),
            "base_height_std_m": float(np.std(wc_z)),
            "heading": wc_heading,
            "frame_displacement": wc_fdisp,
            "n_rendered_frames": raw_wc["n_rendered_frames"],
            "render_times_s": raw_wc["render_times_s"],
            "first_contact_time_s": first_ct,
            "wall_contact_pairs": raw_wc["contacts"]["wall_contact_pairs"],
            "wall_max_force_N": raw_wc["contacts"]["wall_max_force_N"],
            "wall_events_sample": raw_wc["contacts"]["wall_events_sample"],
            "foot_floor_events_filtered": raw_wc["contacts"]["foot_floor_events_filtered"],
            "body_floor_events": wc_bf,
            "fell": len(wc_fall_reasons) > 0,
            "fall_reason": "; ".join(wc_fall_reasons) if wc_fall_reasons else None,
            "wall_contact_detected": first_ct is not None,
            "rendered_trace": _compact_rendered_trace(wc_samples),
        }
        if log_joints and "joint_trace" in raw_wc:
            jt = raw_wc["joint_trace"]
            result["wall_contact"]["joint_metrics"] = compute_joint_metrics(
                t_s=jt["t"],
                q_rad=jt["q"],
                qd_radps=jt["qd"],
                joint_names=GO2_PHYSX_JOINT_NAMES,
                steady_after_s=1.5,
                steady_end_s=first_ct,
            )
            result["wall_contact"]["stepping_metrics"] = compute_stepping_metrics(
                t_s=jt["t"],
                foot_forces_n=jt["foot_forces_n"],
                feet_order=feet_order,
                steady_after_s=1.5,
                steady_end_s=first_ct,
                contact_force_thresh_n=0.5,
                debounce_min_steps=8,
                physics_dt=physics_dt,
            )
            joint_npz_arrays[f"{wc['name']}__t"] = jt["t"]
            joint_npz_arrays[f"{wc['name']}__q"] = jt["q"]
            joint_npz_arrays[f"{wc['name']}__qd"] = jt["qd"]
            joint_npz_arrays[f"{wc['name']}__foot_forces_n"] = jt["foot_forces_n"]
            joint_npz_arrays["joint_names"] = np.asarray(GO2_PHYSX_JOINT_NAMES)
            joint_npz_arrays["feet_order"] = np.asarray(feet_order)
            out_npz = os.path.join(args.out, "joints_telemetry.npz")
            np.savez_compressed(out_npz, **joint_npz_arrays)
            result["joints_telemetry_npz"] = out_npz
            print(f"[p8_go2_hunav] wrote {out_npz}", flush=True)

        result["frame_displacement_summary"] = {
            "thresh_m": disp_thresh,
            "max_single_frame_disp_3d_m": all_max_disp_3d,
            "max_single_frame_disp_xy_m": all_max_disp_xy,
            "total_frames_gt_5cm_3d": all_frames_gt_5cm_3d,
            "total_frames_gt_5cm_xy": all_frames_gt_5cm_xy,
            "per_trial": per_trial_disp,
        }

        # Verified walking camera height on straight_0p5 after calibration
        if "straight_0p5" in result["trials_200hz"]:
            s05 = result["trials_200hz"]["straight_0p5"]
            result["camera_mount"]["verified_walking_straight_0p5_base_z_m"] = s05["base_height_m"]["mean"]
            result["camera_mount"]["verified_walking_straight_0p5_cam_z_m"] = s05["cam_height_m"]["mean"]
            result["camera_mount"]["verified_walking_straight_0p5_cam_pitch_up_deg"] = s05["cam_pitch_up_deg"]["mean"]
            result["camera_mount"]["verified_walking_straight_0p5_cam_roll_deg"] = s05["cam_roll_deg"]["mean"]

        result["pass_fail"] = _evaluate_pass_fail(
            result["trials_200hz"],
            result["wall_contact"],
            crit,
        )

        print(
            f"[p8_go2_hunav] Wall contact detected={result['wall_contact']['wall_contact_detected']} "
            f"first_t={first_ct} pairs={list(result['wall_contact']['wall_contact_pairs'].keys())} "
            f"filtered_floor={result['wall_contact']['foot_floor_events_filtered']} "
            f"bf={wc_bf} fell={result['wall_contact']['fell']}",
            flush=True,
        )
        print(
            f"[p8_go2_hunav] Frame displacement: max_3d={all_max_disp_3d*100:.2f} cm "
            f"max_xy={all_max_disp_xy*100:.2f} cm frames>5cm(3d/xy)={all_frames_gt_5cm_3d}/{all_frames_gt_5cm_xy}",
            flush=True,
        )
        print(
            f"[p8_go2_hunav] PASS/FAIL OVERALL={result['pass_fail']['overall_pass']}",
            flush=True,
        )
        for cname, cdata in result["pass_fail"]["checks"].items():
            print(f"[p8_go2_hunav]   {cname}: {'PASS' if cdata['pass'] else 'FAIL'}", flush=True)

        result["finished_unix_s"] = time.time()
        out_json = os.path.join(args.out, "p8_go2_hunav.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[p8_go2_hunav] wrote {out_json}", flush=True)
        print("[p8_go2_hunav] P8_HUNAV_DONE", flush=True)
        return 0

    except Exception as exc:
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        result["finished_unix_s"] = time.time()
        out_json = os.path.join(args.out, "p8_go2_hunav.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[p8_go2_hunav] ERROR: {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        if robot is not None:
            robot.close()
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
