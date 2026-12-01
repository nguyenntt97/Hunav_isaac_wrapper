#!/usr/bin/env python3
"""Step 0 Part B (P8): Physics Unitree Go2 probe in Isaac Sim 6.2.

Self-contained probe (does not import Part A's common.py) that tests ONLY the
Go2 flat-terrain locomotion policy shipped with Isaac Sim 6.2
(``isaacsim.robot.policy.examples.RobotPolicyRunner`` + ``get_go2_spec``) on a
bare stage:
  - Flat UsdGeom.Mesh floor slab (top at z = 0, collider + ground friction)
  - Straight UsdGeom.Mesh wall (collider, x = 6.5 m >= 4 m from start)
  - DomeLight + DistantLight
  - Articulated Go2 (Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd)
  - Mounted pinhole RGB-D camera as a child of the Go2 base link
    (x +0.23 m, standing height 0.43 m AGL, pitch +9.67 deg up, roll 0 deg)
  - External follow camera for human visual verification

PhysX GPU contact reporting uses ``isaacsim.core.prims.RigidPrim`` contact
force matrices filtered separately against ``/World/Wall`` and ``/World/Floor``.

Outputs:
  - <out>/go2_p8.json (all numbers, true render times, contact prims, command line)
  - <out>/videos/<trial>_mounted.{mp4|avi} and <trial>_external.{mp4|avi}
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from go2_metrics import (  # noqa: E402
    body_rpy_deg,
    build_render_schedule,
    camera_mount_rotmat_usd,
    camera_world_pitch_roll_deg,
    compare_200_vs_240,
    compute_steady_metrics,
    compute_sudden_stop_metrics,
    d435i_usd_camera_params,
    quat_wxyz_to_rotmat,
    world_vec_to_body,
)


def _parse_args() -> argparse.Namespace:
    default_cfg = os.path.abspath(
        os.path.join(_THIS_DIR, "..", "..", "configs", "probe_step0_b.yaml")
    )
    p = argparse.ArgumentParser(description="Step 0 P8: Isaac Sim 6.2 physics Go2 probe.")
    p.add_argument("--config", default=default_cfg, help="Path to probe_step0_b.yaml")
    p.add_argument(
        "--out",
        default=os.path.expanduser("~/output/isaac_step0_probe/b"),
        help="Output directory for go2_p8.json and videos/",
    )
    p.add_argument(
        "--skip-videos",
        action="store_true",
        help="Skip writing videos (telemetry still collected at render cadence).",
    )
    p.add_argument(
        "--only-wall",
        action="store_true",
        help="Run only the wall-contact trial and merge into existing go2_p8.json.",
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

        # Fallback: OpenCV MJPG AVI (always supported without external ffmpeg plugin)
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
        0, 3, 2, 1,  # bottom
        4, 5, 6, 7,  # top (z = 0)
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


def _deinstance_prim(stage: Any, root_path: str) -> int:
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


def _define_mounted_camera(
    stage: Any,
    base_prim_path: str,
    cam_cfg: Dict[str, Any],
    local_z_m: float,
) -> str:
    from pxr import Gf, UsdGeom

    cam_path = f"{base_prim_path}/D435i"
    cam = UsdGeom.Camera.Define(stage, cam_path)
    params = d435i_usd_camera_params(
        width=int(cam_cfg["width"]),
        height=int(cam_cfg["height"]),
        fx=float(cam_cfg["fx"]),
        fy=float(cam_cfg["fy"]),
        cx=float(cam_cfg["cx"]),
        cy=float(cam_cfg["cy"]),
        horizontal_aperture_mm=float(cam_cfg["horizontal_aperture_mm"]),
    )
    cam.CreateFocalLengthAttr().Set(params["focal_length_mm"])
    cam.CreateHorizontalApertureAttr().Set(params["horizontal_aperture_mm"])
    cam.CreateVerticalApertureAttr().Set(params["vertical_aperture_mm"])
    cam.CreateHorizontalApertureOffsetAttr().Set(params["horizontal_aperture_offset_mm"])
    cam.CreateVerticalApertureOffsetAttr().Set(params["vertical_aperture_offset_mm"])
    clip = cam_cfg["clipping_range"]
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(float(clip[0]), float(clip[1])))

    _set_mounted_camera_local_xform(
        stage,
        cam_path,
        mount_x_m=float(cam_cfg["mount_x_m"]),
        mount_y_m=float(cam_cfg.get("mount_y_m", 0.0)),
        mount_z_m=float(local_z_m),
        pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
        roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
    )
    return cam_path


def _set_mounted_camera_local_xform(
    stage: Any,
    cam_path: str,
    mount_x_m: float,
    mount_y_m: float,
    mount_z_m: float,
    pitch_up_deg: float,
    roll_deg: float,
) -> None:
    from pxr import Gf, UsdGeom

    R = camera_mount_rotmat_usd(pitch_up_deg=pitch_up_deg, roll_deg=roll_deg)
    m = Gf.Matrix4d(
        float(R[0, 0]), float(R[1, 0]), float(R[2, 0]), 0.0,
        float(R[0, 1]), float(R[1, 1]), float(R[2, 1]), 0.0,
        float(R[0, 2]), float(R[1, 2]), float(R[2, 2]), 0.0,
        float(mount_x_m), float(mount_y_m), float(mount_z_m), 1.0,
    )
    prim = stage.GetPrimAtPath(cam_path)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(m)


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


def _inspect_shipped_go2(root: str, robot_cfg: Dict[str, Any]) -> Dict[str, Any]:
    import omni.client
    import omni.kit.app
    import isaacsim.robot.policy.examples as pe

    info: Dict[str, Any] = {"assets_root": root, "asset_checks": {}}
    for key, rel in [
        ("isaaclab_go2", robot_cfg["usd_rel_path"]),
        ("robots_go2", robot_cfg["alt_usd_rel_path"]),
    ]:
        url = f"{root.rstrip('/')}/{rel}"
        res, entry = omni.client.stat(url)
        ok = res == omni.client.Result.OK
        info["asset_checks"][key] = {
            "url": url,
            "resolved": bool(ok),
            "result": str(res),
            "size_bytes": int(entry.size) if ok and entry is not None else None,
        }

    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    for ext in ext_mgr.get_extensions():
        if ext.get("name") == "isaacsim.robot.policy.examples":
            info["extension"] = {
                "id": ext.get("id"),
                "name": ext.get("name"),
                "version": ext.get("version"),
                "path": ext.get("path"),
            }
            break

    spec = pe.get_go2_spec()
    physx_art = spec.engines.get("physx")
    env_cfg = pe.PolicyEnvConfig.from_file(physx_art.env_config_path) if physx_art else None
    info["policy_runner_class"] = (
        f"{pe.RobotPolicyRunner.__module__}.{pe.RobotPolicyRunner.__qualname__}"
    )
    info["policy_spec_factory"] = f"{pe.get_go2_spec.__module__}.{pe.get_go2_spec.__qualname__}"
    info["legacy_go2_class"] = (
        f"{pe.Go2FlatTerrainPolicy.__module__}.{pe.Go2FlatTerrainPolicy.__qualname__}"
    )
    info["spec_name"] = spec.name
    info["spec_expected_usd_path"] = spec.usd_path
    info["spec_engines"] = {
        k: {
            "model_path": getattr(v, "model_path", None),
            "env_config_path": getattr(v, "env_config_path", None),
            "descriptor_path": getattr(v, "descriptor_path", None),
            "model_sha256": getattr(v, "model_sha256", None),
        }
        for k, v in spec.engines.items()
    }
    if env_cfg is not None:
        info["env_config_physics_dt"] = getattr(env_cfg.timing, "physics_dt", None)
        info["env_config_decimation"] = getattr(env_cfg.timing, "decimation", None)
        info["env_config_spawn_usd"] = getattr(env_cfg.spawn, "usd_path", None)
    info["runner_init_signature"] = str(inspect.signature(pe.RobotPolicyRunner.__init__))
    return info


def main() -> int:
    args = _parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    os.makedirs(args.out, exist_ok=True)
    video_dir = os.path.join(args.out, "videos")
    os.makedirs(video_dir, exist_ok=True)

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

    result: Dict[str, Any] = {
        "command": " ".join(sys.argv),
        "config_path": os.path.abspath(args.config),
        "out_dir": os.path.abspath(args.out),
        "started_unix_s": time.time(),
        "isaac_version": None,
        "inspection": {},
        "camera_mount": {},
        "policy_walks": None,
        "stopped_early_reason": None,
        "trials_200hz": {},
        "trials_240hz": {},
        "comparison_200_vs_240": None,
        "wall_contact": None,
        "videos": {},
    }

    runner = None
    phys_cb_id = None

    try:
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim
        from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
        from isaacsim.core.version import get_version
        from isaacsim.storage.native import get_assets_root_path

        ext_mgr = omni.kit.app.get_app().get_extension_manager()
        if not ext_mgr.is_extension_enabled("isaacsim.robot.policy.examples"):
            ext_mgr.set_extension_enabled_immediate("isaacsim.robot.policy.examples", True)

        from isaacsim.robot.policy.examples import RobotPolicyRunner, get_go2_spec

        result["isaac_version"] = list(get_version())
        assets_root = get_assets_root_path()
        if not assets_root:
            raise RuntimeError("get_assets_root_path() returned empty/None")

        result["inspection"] = _inspect_shipped_go2(assets_root, cfg["robot"])
        print(
            f"[go2_p8] Isaac Sim {result['isaac_version']} | "
            f"runner={result['inspection']['policy_runner_class']} | "
            f"expected_usd={result['inspection']['spec_expected_usd_path']}",
            flush=True,
        )

        SimulationManager.set_backend("torch")
        SimulationManager.set_physics_sim_device("cuda")

        primary_hz = int(cfg["timing"]["primary"]["physics_hz"])
        primary_dt = 1.0 / float(primary_hz)
        world = World(
            stage_units_in_meters=1.0,
            physics_dt=primary_dt,
            rendering_dt=primary_dt,
            backend="torch",
            device="cuda",
        )
        stage = omni.usd.get_context().get_stage()
        floor_path = _create_flat_mesh_floor(stage, cfg["stage"])
        wall_path = _create_mesh_wall(stage, cfg["stage"]["wall"])
        _create_lights(stage, cfg["stage"]["lighting"])

        robot_cfg = cfg["robot"]
        go2_usd_url = f"{assets_root.rstrip('/')}/{robot_cfg['usd_rel_path']}"
        spawn_pos = [float(x) for x in robot_cfg["spawn_pos"]]
        spawn_quat = [float(x) for x in robot_cfg["spawn_quat_wxyz"]]

        # Shipped Isaac Sim 6.2 Go2 policy spec + RobotPolicyRunner ONLY
        spec = get_go2_spec(usd_path=go2_usd_url)
        runner = RobotPolicyRunner(
            spec,
            prim_path=robot_cfg["prim_path"],
            position=spawn_pos,
            orientation=spawn_quat,
        )
        runner.spawn()

        if robot_cfg.get("deinstance", True):
            n_deinst = _deinstance_prim(stage, robot_cfg["prim_path"])
            result["inspection"]["deinstanced_prims"] = n_deinst

        # GPU-compatible PhysX contact view: filter col 0 = Wall, col 1 = Floor
        rp_contacts = RigidPrim(
            f"{robot_cfg['prim_path']}/.*",
            track_contact_forces=True,
            contact_filter_prim_paths_expr=[wall_path, floor_path],
        )
        result["inspection"]["contact_api_used"] = (
            "isaacsim.core.prims.RigidPrim(track_contact_forces=True, "
            f"contact_filter_prim_paths_expr=[{wall_path!r}, {floor_path!r}])"
        )
        result["inspection"]["contact_tracked_links"] = list(rp_contacts.prim_paths)
        result["inspection"]["runner_engine"] = runner.engine
        result["inspection"]["runner_physics_dt"] = runner.physics_dt
        result["inspection"]["runner_decimation"] = runner.decimation

        base_prim_path = _find_go2_base_prim(stage, robot_cfg["prim_path"])
        cam_cfg = cfg["camera"]
        init_local_z = float(cam_cfg["target_standing_height_m"]) - float(
            cam_cfg["default_standing_base_z_m"]
        )
        mounted_cam_path = _define_mounted_camera(stage, base_prim_path, cam_cfg, init_local_z)
        ext_cam_path = _define_external_camera(stage)
        result["camera_mount"]["base_prim_path"] = base_prim_path
        result["camera_mount"]["mounted_cam_path"] = mounted_cam_path
        result["camera_mount"]["initial_local_z_m"] = init_local_z

        rp_mounted = rep.create.render_product(
            mounted_cam_path, (int(cam_cfg["width"]), int(cam_cfg["height"]))
        )
        ann_mounted = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_mounted.attach(rp_mounted)

        ext_cfg = cfg["external_camera"]
        rp_ext = rep.create.render_product(
            ext_cam_path, (int(ext_cfg["width"]), int(ext_cfg["height"]))
        )
        ann_ext = rep.AnnotatorRegistry.get_annotator("rgb")
        ann_ext.attach(rp_ext)

        # Warm up Replicator render graph before first simulation reset
        for _ in range(10):
            app.update()

        cb_state: Dict[str, Any] = {
            "ready": False,
            "failed": False,
            "error": None,
            "cmd": [0.0, 0.0, 0.0],
            "target_start_pos": list(spawn_pos),
            "physics_steps": 0,
        }

        def _on_physics_step(dt: float, _context: Any = None) -> None:
            if cb_state["failed"] or runner is None or runner.articulation is None:
                return
            if not runner.articulation.is_physics_tensor_entity_valid():
                cb_state["ready"] = False
            try:
                if cb_state["ready"]:
                    runner.step(dt, cb_state["cmd"])
                else:
                    if runner._controller is None:
                        runner.restart_from_default_state(cb_state["cmd"])
                    if list(cb_state["target_start_pos"]) != list(spawn_pos):
                        runner.articulation.set_default_state(
                            positions=[list(cb_state["target_start_pos"])],
                            orientations=[list(spawn_quat)],
                        )
                        runner.restart_from_default_state(cb_state["cmd"])
                    elif cb_state["physics_steps"] > 0:
                        runner.articulation.set_default_state(
                            positions=[list(spawn_pos)],
                            orientations=[list(spawn_quat)],
                        )
                        runner.restart_from_default_state(cb_state["cmd"])
                    cb_state["ready"] = True
                cb_state["physics_steps"] += 1
            except Exception as exc:
                cb_state["failed"] = True
                cb_state["error"] = traceback.format_exc()
                print(f"[go2_p8] ERROR in physics callback: {exc}", flush=True)

        phys_cb_id = SimulationManager.register_callback(
            _on_physics_step, IsaacEvents.POST_PHYSICS_STEP
        )

        def _read_robot_state() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            art = runner.articulation
            pos, quat = art.get_world_poses()
            lin_v, ang_v = art.get_velocities()
            return (
                _to_numpy(pos)[0].astype(np.float64),
                _to_numpy(quat)[0].astype(np.float64),
                _to_numpy(lin_v)[0].astype(np.float64),
                _to_numpy(ang_v)[0].astype(np.float64),
            )

        R_b_usd = camera_mount_rotmat_usd(
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
            roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
        )
        mount_local_xyz = np.array(
            [
                float(cam_cfg["mount_x_m"]),
                float(cam_cfg.get("mount_y_m", 0.0)),
                init_local_z,
            ],
            dtype=np.float64,
        )

        def _compute_cam_world_pose(
            base_pos: np.ndarray, base_quat_wxyz: np.ndarray
        ) -> Tuple[np.ndarray, np.ndarray]:
            R_w_b = quat_wxyz_to_rotmat(base_quat_wxyz)
            cam_pos = base_pos + R_w_b @ mount_local_xyz
            R_w_usd = R_w_b @ R_b_usd
            return cam_pos, R_w_usd

        def _poll_contacts(dt: float, t_now: float, state: Dict[str, Any]) -> int:
            """Read GPU PhysX contact force matrix (col 0 = wall, col 1 = floor)."""
            fm = _to_numpy(rp_contacts.get_contact_force_matrix(dt=dt))
            # Expected shape: (num_links, 2, 3)
            wall_norms = np.linalg.norm(fm[:, 0, :], axis=-1)
            floor_norms = np.linalg.norm(fm[:, 1, :], axis=-1)

            body_floor_step = 0
            for idx, link_path in enumerate(rp_contacts.prim_paths):
                wf = float(wall_norms[idx])
                ff = float(floor_norms[idx])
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
            physics_hz: int,
            start_pos: Sequence[float],
            settle_s: float,
        ) -> float:
            dt = 1.0 / float(physics_hz)
            world.stop()
            world.set_simulation_dt(physics_dt=dt, rendering_dt=dt)
            cb_state["ready"] = False
            cb_state["cmd"] = [0.0, 0.0, 0.0]
            cb_state["target_start_pos"] = [float(v) for v in start_pos]

            world.reset()
            rp_contacts.initialize()

            n_settle = int(round(settle_s * physics_hz))
            z_samples: List[float] = []
            for i in range(n_settle):
                # Render last 3 steps of settle so Replicator buffers are populated
                do_render = i >= (n_settle - 3)
                if do_render:
                    pos_pre, _, _, _ = _read_robot_state()
                    _update_external_camera(
                        stage,
                        ext_cam_path,
                        pos_pre,
                        ext_cfg["offset_m"],
                        float(ext_cfg["lookat_z_offset_m"]),
                    )
                world.step(render=do_render)
                if cb_state["failed"]:
                    raise RuntimeError(f"Policy callback failed during settle:\n{cb_state['error']}")
                if i >= n_settle // 2:
                    pos, _, _, _ = _read_robot_state()
                    z_samples.append(float(pos[2]))
            return (
                float(np.mean(z_samples))
                if z_samples
                else float(cam_cfg["default_standing_base_z_m"])
            )

        # Calibrate mounted camera local Z so standing camera height == 0.43 m
        standing_z_cal = _reset_and_settle(
            physics_hz=primary_hz,
            start_pos=spawn_pos,
            settle_s=float(cfg["commands"]["settle_s"]),
        )
        cal_local_z = float(cam_cfg["target_standing_height_m"]) - standing_z_cal
        mount_local_xyz[2] = cal_local_z
        _set_mounted_camera_local_xform(
            stage,
            mounted_cam_path,
            mount_x_m=float(cam_cfg["mount_x_m"]),
            mount_y_m=float(cam_cfg.get("mount_y_m", 0.0)),
            mount_z_m=cal_local_z,
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
            roll_deg=float(cam_cfg.get("roll_deg", 0.0)),
        )
        world.step(render=True)
        pos_cal, quat_cal, _, _ = _read_robot_state()
        cam_pos_cal, R_cam_cal = _compute_cam_world_pose(pos_cal, quat_cal)
        cam_pitch_cal, cam_roll_cal = camera_world_pitch_roll_deg(R_cam_cal)
        result["camera_mount"].update(
            {
                "standing_base_z_m": standing_z_cal,
                "calibrated_local_z_m": cal_local_z,
                "verified_standing_cam_z_m": float(cam_pos_cal[2]),
                "verified_standing_cam_pitch_up_deg": float(cam_pitch_cal),
                "verified_standing_cam_roll_deg": float(cam_roll_cal),
            }
        )
        print(
            f"[go2_p8] Standing base_z={standing_z_cal:.4f} m -> mounted cam_z={cam_pos_cal[2]:.4f} m, "
            f"pitch_up={cam_pitch_cal:.2f} deg, roll={cam_roll_cal:.2f} deg",
            flush=True,
        )

        def _run_trial(
            trial_name: str,
            tag_prefix: str,
            physics_hz: int,
            cadence: Sequence[int],
            cmd: Sequence[float],
            duration_s: float,
            start_pos: Sequence[float],
            switch_to_zero_at_s: Optional[float] = None,
            stop_after_wall_contact_s: Optional[float] = None,
        ) -> Dict[str, Any]:
            _reset_and_settle(
                physics_hz=physics_hz,
                start_pos=start_pos,
                settle_s=float(cfg["commands"]["settle_s"]),
            )
            start_pos_actual, _, _, _ = _read_robot_state()

            c_state: Dict[str, Any] = {
                "foot_floor_events": 0,
                "body_floor_events": 0,
                "first_wall_contact_s": None,
                "wall_contact_pairs": {},
                "wall_max_force_N": {},
                "wall_events": [],
            }

            schedule = build_render_schedule(physics_hz, cadence, duration_s)
            dt = 1.0 / float(physics_hz)
            vid_key = f"{tag_prefix}_{trial_name}"

            w_mounted: Optional[_VideoWriter] = None
            w_ext: Optional[_VideoWriter] = None
            if not args.skip_videos:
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
            step_counter = 0

            for entry in schedule:
                substeps = int(entry["substeps"])
                for s_idx in range(substeps):
                    t_cur = step_counter * dt
                    if switch_to_zero_at_s is not None and t_cur >= switch_to_zero_at_s:
                        cb_state["cmd"] = [0.0, 0.0, 0.0]
                    else:
                        cb_state["cmd"] = [float(cmd[0]), float(cmd[1]), float(cmd[2])]

                    is_render = s_idx == (substeps - 1)
                    if is_render:
                        pos_pre, _, _, _ = _read_robot_state()
                        _update_external_camera(
                            stage,
                            ext_cam_path,
                            pos_pre,
                            ext_cfg["offset_m"],
                            float(ext_cfg["lookat_z_offset_m"]),
                        )
                    world.step(render=is_render)
                    if cb_state["failed"]:
                        raise RuntimeError(
                            f"Policy callback failed in {trial_name}:\n{cb_state['error']}"
                        )
                    step_counter += 1
                    t_now = round(step_counter * dt, 9)

                    body_floor_step = _poll_contacts(dt, t_now, c_state)

                    pos, quat, lin_v, ang_v = _read_robot_state()
                    vel_b = world_vec_to_body(lin_v, quat)
                    ang_b = world_vec_to_body(ang_v, quat)
                    rpy = body_rpy_deg(quat)
                    cam_pos, R_cam = _compute_cam_world_pose(pos, quat)
                    cam_pitch, cam_roll = camera_world_pitch_roll_deg(R_cam)

                    samples.append(
                        {
                            "step": step_counter,
                            "t": t_now,
                            "rendered": is_render,
                            "base_pos": pos.tolist(),
                            "base_quat_wxyz": quat.tolist(),
                            "base_rpy_deg": [float(rpy[0]), float(rpy[1]), float(rpy[2])],
                            "vel_body": vel_b.tolist(),
                            "ang_vel_body": ang_b.tolist(),
                            "cam_pos": cam_pos.tolist(),
                            "cam_pitch_up_deg": float(cam_pitch),
                            "cam_roll_deg": float(cam_roll),
                            "body_floor_contacts": body_floor_step,
                        }
                    )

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
                    and (step_counter * dt - c_state["first_wall_contact_s"])
                    >= stop_after_wall_contact_s
                ):
                    break

            vid_info: Dict[str, Any] = {}
            if w_mounted is not None:
                vid_info["mounted"] = w_mounted.close()
            if w_ext is not None:
                vid_info["external"] = w_ext.close()
            result["videos"][vid_key] = vid_info

            return {
                "physics_hz": physics_hz,
                "policy_decimation": runner.decimation,
                "effective_policy_hz": float(physics_hz) / float(runner.decimation),
                "cadence": list(cadence),
                "start_pos_actual": start_pos_actual.tolist(),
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

        walk_gate = cfg["walk_gate"]
        primary_cadence = cfg["timing"]["primary"]["render_cadence"]

        if args.only_wall:
            existing_path = os.path.join(args.out, "go2_p8.json")
            if os.path.isfile(existing_path):
                with open(existing_path, "r", encoding="utf-8") as fh:
                    prev = json.load(fh)
                # Preserve prior 200Hz/240Hz results and previous wall attempt
                for keep_k in (
                    "policy_walks",
                    "stopped_early_reason",
                    "trials_200hz",
                    "trials_240hz",
                    "comparison_200_vs_240",
                    "videos",
                ):
                    if keep_k in prev:
                        result[keep_k] = prev[keep_k]
                if prev.get("wall_contact") is not None:
                    result["wall_contact_prior_4m_attempt"] = prev["wall_contact"]

        # 1. Run 200 Hz trials (skipped when --only-wall)
        policy_walks = True
        for trial in ([] if args.only_wall else cfg["commands"]["trials_200hz"]):
            tname = trial["name"]
            ttype = trial["type"]
            cmd = trial["cmd"]
            print(f"[go2_p8] Running 200 Hz trial '{tname}' cmd={cmd} ...", flush=True)

            if ttype == "sudden_stop":
                total_dur = float(trial["cruise_s"]) + float(trial["stop_s"])
                raw = _run_trial(
                    trial_name=tname,
                    tag_prefix="200hz",
                    physics_hz=primary_hz,
                    cadence=primary_cadence,
                    cmd=cmd,
                    duration_s=total_dur,
                    start_pos=spawn_pos,
                    switch_to_zero_at_s=float(trial["cruise_s"]),
                )
                metrics = compute_sudden_stop_metrics(
                    samples=raw["samples"],
                    cmd=cmd,
                    cruise_s=float(trial["cruise_s"]),
                    steady_after_s=float(trial["steady_after_s"]),
                    stop_vel_thresh_mps=float(trial["stop_vel_thresh_mps"]),
                    stop_sustain_s=float(trial["stop_sustain_s"]),
                    min_base_z_m=float(walk_gate["min_base_z_m"]),
                    max_tilt_deg=float(walk_gate["max_tilt_deg"]),
                )
            else:
                raw = _run_trial(
                    trial_name=tname,
                    tag_prefix="200hz",
                    physics_hz=primary_hz,
                    cadence=primary_cadence,
                    cmd=cmd,
                    duration_s=float(trial["duration_s"]),
                    start_pos=spawn_pos,
                )
                metrics = compute_steady_metrics(
                    samples=raw["samples"],
                    cmd=cmd,
                    steady_after_s=float(trial["steady_after_s"]),
                    min_base_z_m=float(walk_gate["min_base_z_m"]),
                    max_tilt_deg=float(walk_gate["max_tilt_deg"]),
                )

            metrics["physics_hz"] = raw["physics_hz"]
            metrics["policy_decimation"] = raw["policy_decimation"]
            metrics["effective_policy_hz"] = raw["effective_policy_hz"]
            metrics["cadence"] = raw["cadence"]
            metrics["start_pos_actual"] = raw["start_pos_actual"]
            metrics["n_rendered_frames"] = raw["n_rendered_frames"]
            metrics["render_times_s"] = raw["render_times_s"]
            metrics["contacts"] = raw["contacts"]
            warn_z = float(walk_gate.get("nominal_base_z_warn_m", 0.25))
            bz_mean = metrics["base_height_m"]["mean"]
            metrics["crouch_warning"] = bz_mean is not None and bz_mean < warn_z
            result["trials_200hz"][tname] = metrics

            print(
                f"[go2_p8] 200Hz {tname}: vx={metrics['vx_body_mps']['mean']:.3f} "
                f"vy={metrics['vy_body_mps']['mean']:.3f} wz={metrics['wz_body_radps']['mean']:.3f} "
                f"z={bz_mean:.3f} body_floor={metrics['body_floor_contacts']} "
                f"foot_floor={raw['contacts']['foot_floor_events_filtered']} fell={metrics['fell']}",
                flush=True,
            )

            if trial.get("gate_walk", False):
                vx_mean = metrics["vx_body_mps"]["mean"] or 0.0
                net_dx = metrics["net_dx_steady_m"]
                vx_cmd = float(cmd[0])
                reasons = []
                if metrics["fell"]:
                    reasons.append(f"fell({metrics['fall_reason']})")
                if vx_cmd > 0 and vx_mean < float(walk_gate["min_forward_speed_ratio"]) * vx_cmd:
                    reasons.append(
                        f"vx_mean={vx_mean:.3f} < {walk_gate['min_forward_speed_ratio']}*{vx_cmd}"
                    )
                if vx_cmd > 0 and net_dx < float(walk_gate["min_forward_displacement_m"]):
                    reasons.append(
                        f"net_dx={net_dx:.3f} < {walk_gate['min_forward_displacement_m']}"
                    )
                if reasons:
                    policy_walks = False
                    result["policy_walks"] = False
                    result["stopped_early_reason"] = "; ".join(reasons)
                    print(
                        f"[go2_p8] WALK GATE FAILED on {tname}: {result['stopped_early_reason']}. "
                        "Stopping P8 as instructed.",
                        flush=True,
                    )
                    break

        if policy_walks:
            result["policy_walks"] = True

            # 2. Run 240 Hz comparison on straight_0p5 and sudden_stop_0p8
            comp_cfg = cfg["timing"]["comparison_240hz"]
            hz_240 = int(comp_cfg["physics_hz"])
            cad_240 = comp_cfg["render_cadence"]
            trials_by_name = {t["name"]: t for t in cfg["commands"]["trials_200hz"]}

            for tname in ([] if args.only_wall else cfg["commands"]["trials_240hz"]):
                trial = trials_by_name[tname]
                ttype = trial["type"]
                cmd = trial["cmd"]
                print(f"[go2_p8] Running 240 Hz comparison '{tname}' cmd={cmd} ...", flush=True)
                if ttype == "sudden_stop":
                    total_dur = float(trial["cruise_s"]) + float(trial["stop_s"])
                    raw = _run_trial(
                        trial_name=tname,
                        tag_prefix="240hz",
                        physics_hz=hz_240,
                        cadence=cad_240,
                        cmd=cmd,
                        duration_s=total_dur,
                        start_pos=spawn_pos,
                        switch_to_zero_at_s=float(trial["cruise_s"]),
                    )
                    metrics = compute_sudden_stop_metrics(
                        samples=raw["samples"],
                        cmd=cmd,
                        cruise_s=float(trial["cruise_s"]),
                        steady_after_s=float(trial["steady_after_s"]),
                        stop_vel_thresh_mps=float(trial["stop_vel_thresh_mps"]),
                        stop_sustain_s=float(trial["stop_sustain_s"]),
                        min_base_z_m=float(walk_gate["min_base_z_m"]),
                        max_tilt_deg=float(walk_gate["max_tilt_deg"]),
                    )
                else:
                    raw = _run_trial(
                        trial_name=tname,
                        tag_prefix="240hz",
                        physics_hz=hz_240,
                        cadence=cad_240,
                        cmd=cmd,
                        duration_s=float(trial["duration_s"]),
                        start_pos=spawn_pos,
                    )
                    metrics = compute_steady_metrics(
                        samples=raw["samples"],
                        cmd=cmd,
                        steady_after_s=float(trial["steady_after_s"]),
                        min_base_z_m=float(walk_gate["min_base_z_m"]),
                        max_tilt_deg=float(walk_gate["max_tilt_deg"]),
                    )
                metrics["physics_hz"] = raw["physics_hz"]
                metrics["policy_decimation"] = raw["policy_decimation"]
                metrics["effective_policy_hz"] = raw["effective_policy_hz"]
                metrics["cadence"] = raw["cadence"]
                metrics["start_pos_actual"] = raw["start_pos_actual"]
                metrics["n_rendered_frames"] = raw["n_rendered_frames"]
                metrics["render_times_s"] = raw["render_times_s"]
                metrics["contacts"] = raw["contacts"]
                result["trials_240hz"][tname] = metrics
                print(
                    f"[go2_p8] 240Hz {tname}: vx={metrics['vx_body_mps']['mean']:.3f} "
                    f"z={metrics['base_height_m']['mean']:.3f} fell={metrics['fell']}",
                    flush=True,
                )

            if not args.only_wall:
                result["comparison_200_vs_240"] = compare_200_vs_240(
                    result["trials_200hz"],
                    result["trials_240hz"],
                    threshold_pct=float(comp_cfg["equivalence_threshold_pct"]),
                )
                print(
                    f"[go2_p8] 200 vs 240 Hz equivalent (<5%): "
                    f"{result['comparison_200_vs_240']['equivalent']} "
                    f"(max_rel_diff={result['comparison_200_vs_240']['max_rel_diff_pct']})",
                    flush=True,
                )

            # 3. Wall contact trial at 0.3 m/s (200 Hz)
            wc = cfg["commands"]["wall_contact"]
            print(
                f"[go2_p8] Running wall-contact trial '{wc['name']}' from {wc['start_pos']} "
                f"toward wall at x={cfg['stage']['wall']['x_m']} m ...",
                flush=True,
            )
            raw_wc = _run_trial(
                trial_name=wc["name"],
                tag_prefix="200hz",
                physics_hz=primary_hz,
                cadence=primary_cadence,
                cmd=wc["cmd"],
                duration_s=float(wc["max_duration_s"]),
                start_pos=wc["start_pos"],
                stop_after_wall_contact_s=float(wc["post_contact_s"]),
            )
            wc_samples = raw_wc["samples"]
            result["wall_contact"] = {
                "start_pos_requested": wc["start_pos"],
                "start_pos_actual": raw_wc["start_pos_actual"],
                "wall_x_m": float(cfg["stage"]["wall"]["x_m"]),
                "cmd": wc["cmd"],
                "final_base_pos": wc_samples[-1]["base_pos"] if wc_samples else None,
                "n_rendered_frames": raw_wc["n_rendered_frames"],
                "render_times_s": raw_wc["render_times_s"],
                "first_contact_time_s": raw_wc["contacts"]["first_wall_contact_s"],
                "wall_contact_pairs": raw_wc["contacts"]["wall_contact_pairs"],
                "wall_max_force_N": raw_wc["contacts"]["wall_max_force_N"],
                "wall_events_sample": raw_wc["contacts"]["wall_events_sample"],
                "foot_floor_events_filtered": raw_wc["contacts"]["foot_floor_events_filtered"],
                "body_floor_events": raw_wc["contacts"]["body_floor_events"],
                "wall_contact_detected": raw_wc["contacts"]["first_wall_contact_s"] is not None,
            }
            print(
                f"[go2_p8] Wall contact detected={result['wall_contact']['wall_contact_detected']} "
                f"first_t={result['wall_contact']['first_contact_time_s']} "
                f"pairs={list(result['wall_contact']['wall_contact_pairs'].keys())} "
                f"filtered_floor={result['wall_contact']['foot_floor_events_filtered']}",
                flush=True,
            )

        result["finished_unix_s"] = time.time()
        out_json = os.path.join(args.out, "go2_p8.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[go2_p8] wrote {out_json}", flush=True)
        print("[go2_p8] P8_DONE", flush=True)
        return 0
    except Exception as exc:
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        result["finished_unix_s"] = time.time()
        out_json = os.path.join(args.out, "go2_p8.json")
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[go2_p8] ERROR: {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        try:
            if phys_cb_id is not None:
                from isaacsim.core.simulation_manager import SimulationManager

                SimulationManager.deregister_callback(phys_cb_id)
        except Exception:
            pass
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
