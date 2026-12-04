#!/usr/bin/env python3
"""Simulated enrollment capture in a textured room with wider stance and two-segment pose variation.

Segment A (rows 0..599, 20 s at 30 Hz): 360 deg turn (0.60 deg/frame) with wider stance and natural small sway/arm motion.
Segment B (rows 600..1199, 20 s at 30 Hz): 360 deg turn (0.60 deg/frame) with 15 alternating in-place stepping cycles (40 fr/cycle).

Writes one TUM-format RGB-D sequence and an evaluation-only eval_gt/ folder:
  <out>/<seq>/rgb/<row>.png  depth/<row>.png (uint16 mm)  rgb.txt  depth.txt  frames.txt  groundtruth.txt  config.yaml
  <out>/<seq>/skip_frames.txt (empty)
  <out>/<seq>/eval_gt/{semantic_ids,skeleton_gt,skeleton_gt.npz,persons_gt.csv,owner.json,camera_gt.json,body_gt.json,mesh_gt.npz,skinned_meshes_eval30.npz,e4_report.json}

Usage (Isaac Sim 6.2 host):
  OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/enroll/e4_capture.py --out-dir ~/output/isaac_e4 --seq isaac_e4_dry --dry-check
  OMNI_KIT_ACCEPT_EULA=YES python fb2_isaac/scripts/enroll/e4_capture.py --out-dir ~/output/isaac_e4 --seq isaac_e4_enroll
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "probe_step0"))
import common  # noqa: E402
import p6_enrollment as p6  # noqa: E402
import e1_capture as e1  # noqa: E402


# ---------------------------------------------------------------------------
# Textured room builder with explicit world-metric primvars:st UVs
# ---------------------------------------------------------------------------

def _add_face_varying_uvs(mesh_prim: Any, uvs: List[Any]) -> None:
    from pxr import Sdf, UsdGeom, Vt

    pv = UsdGeom.PrimvarsAPI(mesh_prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    pv.Set(Vt.Vec2fArray(uvs))


def _create_uv_floor_mesh(
    stage: Any,
    path: str,
    min_xy: Sequence[float],
    max_xy: Sequence[float],
    z: float,
    cell: float,
    uv_scale_m: float,
) -> Any:
    from pxr import Gf, UsdGeom

    prim = common._create_floor_mesh(stage, path, min_xy, max_xy, z, cell)
    mesh = UsdGeom.Mesh(prim)
    pts = list(mesh.GetPointsAttr().Get())
    idx = list(mesh.GetFaceVertexIndicesAttr().Get())
    uvs = [Gf.Vec2f(float(pts[i][0]) / uv_scale_m, float(pts[i][1]) / uv_scale_m) for i in idx]
    _add_face_varying_uvs(prim, uvs)
    mesh.CreateSubdivisionSchemeAttr("none")
    return prim


def _create_uv_box_mesh(
    stage: Any,
    path: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    uv_scale_m: float,
) -> Any:
    from pxr import Gf, UsdGeom

    prim = common._create_box_mesh(stage, path, x0, x1, y0, y1, z0, z1)
    mesh = UsdGeom.Mesh(prim)
    pts = list(mesh.GetPointsAttr().Get())
    counts = list(mesh.GetFaceVertexCountsAttr().Get())
    idx = list(mesh.GetFaceVertexIndicesAttr().Get())

    # Quads order in common._create_box_mesh: -Z, +Z, -Y, +Y, -X, +X
    uvs: List[Any] = []
    pos = 0
    for f_i, cnt in enumerate(counts):
        f_idx = idx[pos : pos + cnt]
        pos += cnt
        for vi in f_idx:
            p = pts[vi]
            if f_i in (0, 1):      # -Z, +Z -> (x, y)
                u, v = float(p[0]) / uv_scale_m, float(p[1]) / uv_scale_m
            elif f_i in (2, 3):    # -Y, +Y -> (x, z)
                u, v = float(p[0]) / uv_scale_m, float(p[2]) / uv_scale_m
            else:                  # -X, +X -> (y, z)
                u, v = float(p[1]) / uv_scale_m, float(p[2]) / uv_scale_m
            uvs.append(Gf.Vec2f(u, v))
    _add_face_varying_uvs(prim, uvs)
    mesh.CreateSubdivisionSchemeAttr("none")
    return prim


def _bind_mdl_or_matte(
    stage: Any,
    prim: Any,
    mat_name: str,
    root_url: str,
    mdl_rel_paths: Sequence[str],
    fallback_albedo: Sequence[float],
    log: Any,
) -> str:
    """Bind the first loadable shipped MDL material, falling back to a matte UsdPreviewSurface."""
    import omni.kit.commands
    from pxr import Gf, Sdf, UsdShade

    for rel in mdl_rel_paths:
        if not rel:
            continue
        mdl_url = f"{root_url.rstrip('/')}/{rel.lstrip('/')}"
        sub_id = Path(rel).stem
        mat_path = f"/World/Materials/{mat_name}"
        try:
            if stage.GetPrimAtPath(mat_path).IsValid():
                stage.RemovePrim(mat_path)
            ok, _ = omni.kit.commands.execute(
                "CreateMdlMaterialPrimCommand",
                mtl_url=mdl_url,
                mtl_name=sub_id,
                mtl_path=mat_path,
                select_new_prim=False,
            )
            mat_prim = stage.GetPrimAtPath(mat_path)
            if ok and mat_prim.IsValid():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(mat_prim))
                log(f"material {mat_name}: bound MDL {mdl_url} (sub={sub_id})")
                return mdl_url
        except Exception as exc:
            log(f"material {mat_name}: CreateMdlMaterialPrimCommand failed for {mdl_url}: {exc}")

        # Direct UsdShade MDL fallback
        try:
            if stage.GetPrimAtPath(mat_path).IsValid():
                stage.RemovePrim(mat_path)
            mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
            sh = UsdShade.Shader.Define(stage, Sdf.Path(f"{mat_path}/Shader"))
            sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
            sh.SetSourceAsset(Sdf.AssetPath(mdl_url), "mdl")
            sh.SetSourceAssetSubIdentifier(sub_id, "mdl")
            mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
            log(f"material {mat_name}: bound UsdShade MDL {mdl_url} (sub={sub_id})")
            return mdl_url
        except Exception as exc:
            log(f"material {mat_name}: UsdShade MDL failed for {mdl_url}: {exc}")

    mat_path = f"/World/Materials/{mat_name}_Matte"
    mat = UsdShade.Material.Define(stage, Sdf.Path(mat_path))
    sh = UsdShade.Shader.Define(stage, Sdf.Path(f"{mat_path}/Shader"))
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in fallback_albedo]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    log(f"material {mat_name}: WARNING fell back to matte albedo={fallback_albedo}")
    return f"matte:{fallback_albedo}"


def build_textured_room(cfg: Dict[str, Any], root_url: str, log: Any) -> Tuple[Any, Dict[str, str]]:
    """Textured floor + textured back/side walls with world-metric UVs and mid-tone diffuse lighting."""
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

    floor = _create_uv_floor_mesh(
        stage,
        "/World/Floor",
        st["floor_min_xy"],
        st["floor_max_xy"],
        float(st["floor_z"]),
        float(st["floor_cell_m"]),
        float(st.get("floor_uv_scale_m", 1.5)),
    )
    floor_mat = _bind_mdl_or_matte(
        stage,
        floor,
        "FloorOak",
        root_url,
        [st.get("floor_mdl", ""), st.get("floor_mdl_fallback", "")],
        st.get("floor_albedo_fallback", [0.42, 0.31, 0.21]),
        log,
    )

    wall_uv = float(st.get("wall_uv_scale_m", 1.5))
    wall_prims = []
    for key, prim_path in (("wall_back", "/World/WallBack"), ("wall_left", "/World/WallLeft"), ("wall_right", "/World/WallRight")):
        if key not in st:
            continue
        w = st[key]
        wp = _create_uv_box_mesh(
            stage, prim_path, w["x_min"], w["x_max"], w["y_min"], w["y_max"], w["z_min"], w["z_max"], wall_uv
        )
        wall_prims.append((key, wp))

    wall_mat = ""
    if wall_prims:
        wall_mat = _bind_mdl_or_matte(
            stage,
            wall_prims[0][1],
            "WallMasonry",
            root_url,
            [st.get("wall_mdl", ""), st.get("wall_mdl_fallback", "")],
            st.get("wall_albedo_fallback", [0.48, 0.44, 0.39]),
            log,
        )
        from pxr import UsdShade

        shared_mat = UsdShade.Material(stage.GetPrimAtPath("/World/Materials/WallMasonry"))
        if not shared_mat.GetPrim().IsValid():
            shared_mat = UsdShade.Material(stage.GetPrimAtPath("/World/Materials/WallMasonry_Matte"))
        for _, wp in wall_prims[1:]:
            UsdShade.MaterialBindingAPI.Apply(wp).Bind(shared_mat)

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(float(st["dome_intensity"]))

    ov_int = float(st.get("overhead_light_intensity", 0.0))
    if ov_int > 0.0:
        sun = UsdLux.DistantLight.Define(stage, Sdf.Path("/World/OverheadLight"))
        sun.CreateIntensityAttr(ov_int)
        sun.CreateAngleAttr(20.0)
        UsdGeom.XformCommonAPI(sun.GetPrim()).SetRotate(Gf.Vec3f(-55.0, 15.0, 25.0))

    return stage, {"floor": floor_mat, "wall": wall_mat}


# ---------------------------------------------------------------------------
# Procedural UsdSkel.Animation controller with auto-calibrated joint axes
# ---------------------------------------------------------------------------

def _quat_from_axis_deg(axis: Sequence[float], deg: float) -> Any:
    from pxr import Gf

    q = Gf.Rotation(Gf.Vec3d(float(axis[0]), float(axis[1]), float(axis[2])), float(deg)).GetQuat()
    return Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(v) for v in q.GetImaginary()]))


def _measure_inner_leg_gap_m(verts: np.ndarray, cxy: np.ndarray, floor_z: float) -> Tuple[float, Dict[str, float]]:
    """Measure horizontal clothed inner-leg gap between left and right legs at knee/shin heights.

    Assumes character is facing -X (yaw0 = 270 deg), so body left-right is along world Y centered at cxy[1].
    """
    z = verts[:, 2] - floor_z
    y = verts[:, 1] - float(cxy[1])
    gaps = []
    for z_lo in np.arange(0.16, 0.54, 0.02):
        sel = (z >= z_lo) & (z < z_lo + 0.02)
        if sel.sum() < 20:
            continue
        ys = y[sel]
        pos = ys[ys > 0.0]
        neg = ys[ys < 0.0]
        if len(pos) < 5 or len(neg) < 5:
            gaps.append(0.0)
        else:
            gaps.append(float(pos.min() - neg.max()))
    if not gaps:
        return 0.0, {"min_m": 0.0, "median_m": 0.0, "max_m": 0.0}
    arr = np.asarray(gaps, dtype=np.float64)
    # Use 25th percentile / min-ish robust inner-leg clearance (knee + upper shin)
    med = float(np.median(arr))
    p25 = float(np.percentile(arr, 25))
    return med, {"min_m": float(arr.min()), "p25_m": p25, "median_m": med, "max_m": float(arr.max())}


class ProceduralRig:
    """Auto-calibrated UsdSkel.Animation driver for wider stance, natural sway, and in-place stepping."""

    def __init__(self, stage: Any, skelroot: Any, skeleton: Any, cxy: np.ndarray, floor_z: float, log: Any) -> None:
        from pxr import Gf, Sdf, UsdSkel, Vt

        self.stage = stage
        self.skelroot = skelroot
        self.skeleton = skeleton
        self.cxy = np.asarray(cxy, dtype=np.float64)
        self.floor_z = float(floor_z)
        self.log = log

        skel = UsdSkel.Skeleton(skeleton)
        self.joints = list(skel.GetJointsAttr().Get() or [])
        rest = list(skel.GetRestTransformsAttr().Get() or [])
        if not self.joints or len(rest) != len(self.joints):
            raise RuntimeError("Missing joints or restTransforms")

        self.smplx_map = common.map_joints_to_smplx(self.joints)
        self.j_idx = {k: self.joints.index(v) for k, v in self.smplx_map.items() if v is not None}

        anim_path = f"{skelroot.GetPath().pathString}/E4ProcAnim"
        self.anim = UsdSkel.Animation.Define(stage, Sdf.Path(anim_path))
        self.anim.CreateJointsAttr(self.joints)
        binding = UsdSkel.BindingAPI.Apply(skelroot)
        binding.CreateAnimationSourceRel().SetTargets([Sdf.Path(anim_path)])

        self.base_t: List[Any] = []
        self.base_r: List[Any] = []
        self.base_s: List[Any] = []
        for m in rest:
            tr = m.ExtractTranslation()
            rot = m.ExtractRotationQuat()
            sx = Gf.Vec3d(m[0][0], m[0][1], m[0][2]).GetLength()
            sy = Gf.Vec3d(m[1][0], m[1][1], m[1][2]).GetLength()
            sz = Gf.Vec3d(m[2][0], m[2][1], m[2][2]).GetLength()
            self.base_t.append(Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2])))
            self.base_r.append(Gf.Quatf(float(rot.GetReal()), Gf.Vec3f(*[float(v) for v in rot.GetImaginary()])))
            self.base_s.append(Gf.Vec3h(float(sx), float(sy), float(sz)))

        self.t_attr = self.anim.CreateTranslationsAttr(Vt.Vec3fArray(self.base_t))
        self.r_attr = self.anim.CreateRotationsAttr(Vt.QuatfArray(self.base_r))
        self.s_attr = self.anim.CreateScalesAttr(Vt.Vec3hArray(self.base_s))

        self.axes: Dict[str, Tuple[Tuple[float, float, float], float]] = {}
        self.base_arm_abd_deg = {"left": 0.0, "right": 0.0}
        self.base_hip_abd_deg = 8.0

    def _apply_deltas(self, deltas: Dict[int, List[Tuple[Tuple[float, float, float], float]]]) -> None:
        from pxr import Vt

        rots = list(self.base_r)
        for ji, ops in deltas.items():
            q_tot = self.base_r[ji]
            for axis, deg in ops:
                if abs(deg) > 1e-6:
                    q_tot = _quat_from_axis_deg(axis, deg) * q_tot
            rots[ji] = q_tot
        self.r_attr.Set(Vt.QuatfArray(rots))

    def _world_smplx_joints(self) -> Dict[str, np.ndarray]:
        names, pts = common.extract_usd_skel_world_joints(self.stage, self.skelroot, self.skeleton)
        idx = {n: i for i, n in enumerate(names)}
        return {k: pts[idx[v]] for k, v in self.smplx_map.items() if v is not None}

    def _probe_axis(
        self,
        joint_key: str,
        child_key: str,
        target_world_dir: np.ndarray,
        test_deg: float = 25.0,
        exclude_axes: Sequence[Tuple[float, float, float]] = (),
    ) -> Tuple[Tuple[float, float, float], float]:
        """Find local cardinal axis and sign (+1/-1) that moves child_key maximally along target_world_dir."""
        ji = self.j_idx[joint_key]
        self._apply_deltas({})
        j0 = self._world_smplx_joints()
        p0 = j0[child_key] - j0[joint_key]
        tdir = np.asarray(target_world_dir, dtype=np.float64)
        tdir = tdir / (np.linalg.norm(tdir) + 1e-12)

        best_score = -1e9
        best_ax = (1.0, 0.0, 0.0)
        best_sgn = 1.0
        for ax in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            if ax in exclude_axes:
                continue
            for sgn in (-1.0, 1.0):
                self._apply_deltas({ji: [(ax, sgn * test_deg)]})
                j1 = self._world_smplx_joints()
                dp = (j1[child_key] - j1[joint_key]) - p0
                sc = float(dp @ tdir)
                if sc > best_score:
                    best_score = sc
                    best_ax = ax
                    best_sgn = sgn
        self._apply_deltas({})
        return best_ax, best_sgn

    def calibrate(self, target_arm_deg: float, target_gap_m: float) -> Dict[str, Any]:
        """Calibrate all joint axes (at yaw = 270 deg facing -X) and tune base arm + hip abduction."""
        self._apply_deltas({})
        j0 = self._world_smplx_joints()
        # Character body frame at yaw0 = 270 deg
        left = (j0["left_shoulder"] - j0["right_shoulder"]) + (j0["left_hip"] - j0["right_hip"])
        left[2] = 0.0
        left /= np.linalg.norm(left) + 1e-12
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fwd = np.cross(left, up)
        fwd /= np.linalg.norm(fwd) + 1e-12

        # Shoulders: abduction = outward/upward, flexion = forward
        self.axes["l_sh_abd"] = self._probe_axis("left_shoulder", "left_elbow", left + 0.5 * up)
        self.axes["r_sh_abd"] = self._probe_axis("right_shoulder", "right_elbow", -left + 0.5 * up)
        self.axes["l_sh_flx"] = self._probe_axis("left_shoulder", "left_elbow", fwd, exclude_axes=[self.axes["l_sh_abd"][0]])
        self.axes["r_sh_flx"] = self._probe_axis("right_shoulder", "right_elbow", fwd, exclude_axes=[self.axes["r_sh_abd"][0]])

        # Elbows: flexion = wrist forward/inward
        self.axes["l_el_flx"] = self._probe_axis("left_elbow", "left_wrist", fwd)
        self.axes["r_el_flx"] = self._probe_axis("right_elbow", "right_wrist", fwd)

        # Hips: abduction = knee outward laterally; flexion = knee forward
        self.axes["l_hip_abd"] = self._probe_axis("left_hip", "left_knee", left)
        self.axes["r_hip_abd"] = self._probe_axis("right_hip", "right_knee", -left)
        self.axes["l_hip_flx"] = self._probe_axis("left_hip", "left_knee", fwd, exclude_axes=[self.axes["l_hip_abd"][0]])
        self.axes["r_hip_flx"] = self._probe_axis("right_hip", "right_knee", fwd, exclude_axes=[self.axes["r_hip_abd"][0]])

        # Knees: flexion = ankle backward (-fwd)
        self.axes["l_kn_flx"] = self._probe_axis("left_knee", "left_ankle", -fwd)
        self.axes["r_kn_flx"] = self._probe_axis("right_knee", "right_ankle", -fwd)

        # Ankles: plantarflexion = foot/toe downward (-up); roll = inward/outward counter-roll
        self.axes["l_ank_plt"] = self._probe_axis("left_ankle", "left_foot", -up)
        self.axes["r_ank_plt"] = self._probe_axis("right_ankle", "right_foot", -up)
        # Ankle roll axis is orthogonal to plantarflexion and vertical: probe moving toe along +left / -left
        self.axes["l_ank_roll"] = self._probe_axis("left_ankle", "left_foot", -left, exclude_axes=[self.axes["l_ank_plt"][0]])
        self.axes["r_ank_roll"] = self._probe_axis("right_ankle", "right_foot", left, exclude_axes=[self.axes["r_ank_plt"][0]])

        # Spine1: lateral roll (neck toward +left), pitch (neck toward +fwd), yaw (left_shoulder toward +fwd)
        self.axes["sp_roll"] = self._probe_axis("spine1", "neck", left)
        self.axes["sp_pitch"] = self._probe_axis("spine1", "neck", fwd, exclude_axes=[self.axes["sp_roll"][0]])
        self.axes["sp_yaw"] = self._probe_axis(
            "spine1", "left_shoulder", fwd, exclude_axes=[self.axes["sp_roll"][0], self.axes["sp_pitch"][0]]
        )

        # Head: pitch (tilt forward) and yaw
        self.axes["hd_pitch"] = self._probe_axis("neck", "head", fwd)
        self.axes["hd_roll"] = self._probe_axis("neck", "head", left, exclude_axes=[self.axes["hd_pitch"][0]])

        # Tune base arm abduction to target_arm_deg
        names, pts = common.extract_usd_skel_world_joints(self.stage, self.skelroot, self.skeleton)
        al0, ar0 = p6._compute_arm_torso_angles_deg(names, pts)
        self.log(f"Rest arm-to-torso angles: L={al0:.1f} deg, R={ar0:.1f} deg")
        for side, key, jkey in (("left", "l_sh_abd", "left_shoulder"), ("right", "r_sh_abd", "right_shoulder")):
            best_d, best_e = 0.0, 1e9
            ax, sgn = self.axes[key]
            for d in np.linspace(-25.0, 25.0, 26):
                self._apply_deltas({self.j_idx[jkey]: [(ax, sgn * float(d))]})
                n2, p2 = common.extract_usd_skel_world_joints(self.stage, self.skelroot, self.skeleton)
                a2 = p6._compute_arm_torso_angles_deg(n2, p2)[0 if side == "left" else 1]
                err = abs(a2 - target_arm_deg)
                if err < best_e:
                    best_e, best_d = err, float(d)
            self.base_arm_abd_deg[side] = best_d

        # Tune base hip abduction to achieve target clothed inner-leg gap (e.g. 0.175 m in [0.15, 0.20])
        best_habd = 7.0
        best_gerr = 1e9
        best_gap_info: Dict[str, float] = {}
        for habd in np.linspace(3.0, 15.0, 25):
            self.base_hip_abd_deg = float(habd)
            self.apply_pose(0.0, {})
            meshes = e1.skinned_world_meshes(self.stage, self.skelroot)
            verts = np.concatenate([p for p, _ in meshes.values()])
            gap_m, ginfo = _measure_inner_leg_gap_m(verts, self.cxy, self.floor_z)
            err = abs(gap_m - target_gap_m)
            if err < best_gerr:
                best_gerr = err
                best_habd = float(habd)
                best_gap_info = ginfo
        self.base_hip_abd_deg = best_habd
        self.apply_pose(0.0, {})
        names, pts = common.extract_usd_skel_world_joints(self.stage, self.skelroot, self.skeleton)
        al, ar = p6._compute_arm_torso_angles_deg(names, pts)
        self.log(
            f"Calibrated base stance: hip_abd={self.base_hip_abd_deg:.2f} deg -> inner-leg gap "
            f"med={best_gap_info.get('median_m', 0)*100:.1f} cm (p25={best_gap_info.get('p25_m', 0)*100:.1f}, "
            f"min={best_gap_info.get('min_m', 0)*100:.1f} cm); arms L={al:.1f} R={ar:.1f} deg"
        )
        return {
            "base_hip_abd_deg": self.base_hip_abd_deg,
            "base_arm_abd_deg": dict(self.base_arm_abd_deg),
            "base_arm_to_torso_deg": {"left": float(al), "right": float(ar)},
            "inner_leg_gap_m": best_gap_info,
            "axes": {k: {"axis": list(v[0]), "sign": float(v[1])} for k, v in self.axes.items()},
        }

    def apply_pose(self, _unused: float, p: Dict[str, float]) -> None:
        """Apply base wider stance + pose delta dictionary to the UsdSkel.Animation."""
        deltas: Dict[int, List[Tuple[Tuple[float, float, float], float]]] = {}

        def add(jkey: str, axis_key: str, deg: float) -> None:
            if abs(deg) < 1e-6 or jkey not in self.j_idx or axis_key not in self.axes:
                return
            ax, sgn = self.axes[axis_key]
            deltas.setdefault(self.j_idx[jkey], []).append((ax, sgn * float(deg)))

        habd = self.base_hip_abd_deg
        # Base wider stance + leg articulation
        add("left_hip", "l_hip_abd", habd)
        add("right_hip", "r_hip_abd", habd)
        add("left_hip", "l_hip_flx", p.get("l_hip_flx", 0.0))
        add("right_hip", "r_hip_flx", p.get("r_hip_flx", 0.0))
        add("left_knee", "l_kn_flx", p.get("l_kn_flx", 0.0))
        add("right_knee", "r_kn_flx", p.get("r_kn_flx", 0.0))
        add("left_ankle", "l_ank_plt", p.get("l_ank_plt", 0.0))
        add("right_ankle", "r_ank_plt", p.get("r_ank_plt", 0.0))

        # Arms: keep clear of torso (~38 deg in A, ~36 deg in B)
        add("left_shoulder", "l_sh_abd", self.base_arm_abd_deg["left"] + p.get("l_sh_abd_d", 0.0))
        add("right_shoulder", "r_sh_abd", self.base_arm_abd_deg["right"] + p.get("r_sh_abd_d", 0.0))
        add("left_shoulder", "l_sh_flx", p.get("l_sh_flx", 0.0))
        add("right_shoulder", "r_sh_flx", p.get("r_sh_flx", 0.0))
        add("left_elbow", "l_el_flx", p.get("l_el_flx", 0.0))
        add("right_elbow", "r_el_flx", p.get("r_el_flx", 0.0))

        # Torso & head
        add("spine1", "sp_roll", p.get("sp_roll", 0.0))
        add("spine1", "sp_pitch", p.get("sp_pitch", 0.0))
        add("spine1", "sp_yaw", p.get("sp_yaw", 0.0))
        add("neck", "hd_pitch", p.get("hd_pitch", 0.0))
        add("neck", "hd_roll", p.get("hd_roll", 0.0))

        self._apply_deltas(deltas)


def compute_frame_motion(i: int, cfg: Dict[str, Any]) -> Tuple[str, float, Dict[str, float], float]:
    """Return (segment, root_yaw_deg, pose_dict, pelvis_lat_m) for frame i in [0, seg_a + seg_b)."""
    cc = cfg["capture"]
    na = int(cc["seg_a_frames"])
    nb = int(cc["seg_b_frames"])
    t_step = int(cc["step_cycle_frames"])
    turn = float(cc["turn_deg"])
    yaw0 = float(cc["start_yaw_deg"])

    if i < na:
        # Segment A: 360 deg turn with natural small sway and arm motion (zero phase at i=0 and i=na)
        ta = i / float(na)
        yaw = yaw0 + turn * ta
        p = {
            "sp_roll": 2.5 * math.sin(2.0 * math.pi * 7.0 * ta),
            "sp_pitch": 1.5 * math.sin(2.0 * math.pi * 5.0 * ta),
            "l_sh_abd_d": 3.5 * math.sin(2.0 * math.pi * 6.0 * ta),
            "r_sh_abd_d": -3.5 * math.sin(2.0 * math.pi * 6.0 * ta),
            "l_sh_flx": 4.0 * math.sin(2.0 * math.pi * 7.0 * ta),
            "r_sh_flx": -4.0 * math.sin(2.0 * math.pi * 7.0 * ta),
            "l_el_flx": 4.0 * (1.0 - math.cos(2.0 * math.pi * 6.0 * ta)),
            "r_el_flx": 4.0 * (1.0 - math.cos(2.0 * math.pi * 6.0 * ta)),
            "hd_pitch": 3.0 * math.sin(2.0 * math.pi * 4.0 * ta),
            "hd_roll": 3.5 * math.sin(2.0 * math.pi * 5.0 * ta),
        }
        pelvis_lat_m = 0.015 * math.sin(2.0 * math.pi * 7.0 * ta)
        return "A", yaw, p, pelvis_lat_m

    # Segment B: 360 deg turn with 15 smooth alternating in-place stepping cycles (40 frames/cycle)
    j = i - na
    tb = j / float(nb)
    yaw = yaw0 + turn + turn * tb
    phi = 2.0 * math.pi * (j / float(t_step))
    s = math.sin(phi)
    u_l = max(0.0, s) ** 1.5
    d_l = max(0.0, -s)
    u_r = max(0.0, -s) ** 1.5
    d_r = max(0.0, s)
    p = {
        "l_hip_flx": 28.0 * u_l - 5.0 * d_l,
        "r_hip_flx": 28.0 * u_r - 5.0 * d_r,
        "l_kn_flx": 4.0 + 44.0 * u_l,
        "r_kn_flx": 4.0 + 44.0 * u_r,
        "l_ank_plt": 10.0 * u_l,
        "r_ank_plt": 10.0 * u_r,
        "l_sh_abd_d": -2.0,
        "r_sh_abd_d": -2.0,
        "l_sh_flx": -12.0 * s,
        "r_sh_flx": 12.0 * s,
        "l_el_flx": 8.0 + 10.0 * max(0.0, -s),
        "r_el_flx": 8.0 + 10.0 * max(0.0, s),
        "sp_yaw": 3.0 * s,
        "sp_roll": 2.5 * s,
    }
    pelvis_lat_m = 0.012 * s
    return "B", yaw, p, pelvis_lat_m


def _eval30_frame_set() -> List[int]:
    """30 held-out frames (15 from Segment A novel-view + 15 from Segment B novel-pose) for GT mesh archival."""
    nv = list(range(3, 600, 6))  # 100 frames
    np_all: List[int] = []
    for c in (3, 7, 11, 14):
        s = 600 + 40 * c
        np_all.extend(range(s, s + 40, 2))  # 80 frames
    pick_a = [nv[int(round(k * (len(nv) - 1) / 14.0))] for k in range(15)]
    pick_b = [np_all[int(round(k * (len(np_all) - 1) / 14.0))] for k in range(15)]
    return sorted(set(pick_a + pick_b))


def main() -> int:
    ap = argparse.ArgumentParser(description="E4 enrollment capture (textured room, wider stance, A+B pose variation)")
    ap.add_argument("--config", default=str(HERE.parents[1] / "configs" / "e4_capture.yaml"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", default="isaac_e4_enroll")
    ap.add_argument("--character", default=None)
    ap.add_argument("--dry-check", action="store_true", help="30-frame dry check (15 A + 15 B) with exposure/texture/gap verification")
    args = ap.parse_args()

    cfg = common.load_config(args.config)
    seq = Path(os.path.expanduser(args.out_dir)) / args.seq
    if seq.exists():
        raise SystemExit(f"{seq} exists, refusing to overwrite")
    gt = seq / "eval_gt"
    cc = cfg["capture"]
    pid = int(cc["person_id"])
    for d in (seq / "rgb", seq / "depth", gt / "semantic_ids" / f"id{pid}", gt / "skeleton_gt"):
        d.mkdir(parents=True)
    logs: List[str] = []

    def log(msg: str) -> None:
        line = f"[E4] {msg}"
        print(line, flush=True)
        logs.append(line)

    char_name = args.character or str(cfg["assets"]["default_character"])
    app = common.boot_simulation_app(cfg, extensions=common.BEHAVIOR_EXTENSIONS)
    rc = 0
    try:
        import carb.settings
        import cv2
        import omni.replicator.core as rep
        from pxr import Gf, Usd, UsdGeom

        try:
            from isaacsim.core.version import get_version

            isaac_version = [str(v) for v in get_version()]
        except Exception as exc:
            isaac_version = [f"unknown ({exc})"]

        root_url = common.get_assets_root()
        char_url = common.resolve_character_url(root_url, char_name, cfg)
        log(f"character={char_name} ({char_url}), isaac={isaac_version[:2]}")
        stage, mat_info = build_textured_room(cfg, root_url, log)
        common.wait_stage_loaded(app, min_updates=20, max_updates=600)

        char_prim = stage.DefinePrim("/World/EnrollChar", "Xform")
        char_prim.GetPayloads().AddPayload(char_url)
        label = f"person_{pid}"
        common.add_semantic_label(char_prim, label)
        common.wait_stage_loaded(app, min_updates=20, max_updates=1200)

        t_attr = char_prim.GetAttribute("xformOp:translate")
        if not (t_attr and t_attr.IsValid()):
            t_attr = UsdGeom.Xformable(char_prim).AddTranslateOp()
        r_attr = char_prim.GetAttribute("xformOp:rotateXYZ")
        if not (r_attr and r_attr.IsValid()):
            r_attr = UsdGeom.Xformable(char_prim).AddRotateXYZOp()

        cxy = np.array([float(v) for v in cc["character_xy"]], dtype=np.float64)
        floor_z = float(cfg["stage"]["floor_z"])
        yaw0 = float(cc["start_yaw_deg"])
        t_attr.Set(Gf.Vec3d(float(cxy[0]), float(cxy[1]), floor_z))
        r_attr.Set(Gf.Vec3f(0.0, 0.0, yaw0))
        app.update()

        skelroot, skeleton = common.find_skelroot_and_skeleton(char_prim)
        if skelroot is None or skeleton is None:
            raise RuntimeError("no SkelRoot / Skeleton")

        rig = ProceduralRig(stage, skelroot, skeleton, cxy, floor_z, log)
        calib = rig.calibrate(float(cc["apose_target_arm_deg"]), float(cc["target_inner_leg_gap_m"]))

        def set_character_state(yaw_deg: float, pose_dict: Dict[str, float], pelvis_lat_m: float = 0.0) -> Tuple[np.ndarray, float]:
            """Set pose + yaw + lateral sway and ground the lowest shoe vertex to floor_z."""
            rig.apply_pose(0.0, pose_dict)
            # Local left unit vector in world XY for root yaw (at yaw0=270 deg, left = (0, -1))
            dyaw = math.radians(yaw_deg - yaw0)
            lx, ly = math.sin(dyaw), -math.cos(dyaw)
            px = float(cxy[0]) + pelvis_lat_m * lx
            py = float(cxy[1]) + pelvis_lat_m * ly
            r_attr.Set(Gf.Vec3f(0.0, 0.0, float(yaw_deg)))
            t_attr.Set(Gf.Vec3d(px, py, floor_z))
            meshes_now = e1.skinned_world_meshes(stage, skelroot)
            verts_now = np.concatenate([p for p, _ in meshes_now.values()])
            z_min = float(verts_now[:, 2].min())
            dz = floor_z - z_min
            t_attr.Set(Gf.Vec3d(px, py, floor_z + dz))
            verts_now[:, 2] += dz
            return verts_now, floor_z + dz

        cam_cfg = cfg["camera"]
        W, H = int(cam_cfg["width"]), int(cam_cfg["height"])
        cam_path = "/World/D435i"
        common.create_d435i_camera(
            stage,
            cam_path,
            cam_cfg,
            position_local=(0.0, 0.0, float(cam_cfg["height_above_floor_m"])),
            pitch_up_deg=float(cam_cfg["pitch_up_deg"]),
            roll_deg=float(cam_cfg["roll_deg"]),
        )
        K = common.intrinsics_matrix(cam_cfg)
        _, R, t = common.get_camera_world_pose_cv(stage, cam_path)
        tilt = common.tilt_angles(R.T @ np.array([0.0, 0.0, 1.0]))
        log(f"camera t={np.round(t, 4).tolist()}, tilt pitch={tilt[0]:+.4f} roll={tilt[1]:+.4f} deg")

        rp = rep.create.render_product(cam_path, (W, H))
        ann = {
            "rgb": rep.AnnotatorRegistry.get_annotator("rgb"),
            "depth": rep.AnnotatorRegistry.get_annotator("distance_to_image_plane"),
            "sem": rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False}),
        }
        for a in ann.values():
            a.attach(rp)
        for _ in range(int(cc["warmup_updates"])):
            app.update()
        fps = int(cfg["sim"]["render_hz"])
        s = carb.settings.get_settings()
        render_settings = {
            k: s.get(k)
            for k in (
                "/rtx/rendermode",
                "/rtx/post/aa/op",
                "/rtx/post/dlss/execMode",
                "/rtx/rtpt/enabled",
                "/omni/replicator/RTSubframes",
                "/rtx/post/tonemap/op",
                "/rtx/post/histogram/enabled",
            )
        }
        log(f"render settings: {render_settings}")

        def step() -> None:
            rep.orchestrator.step(delta_time=1.0 / float(fps), pause_timeline=False)

        def read() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            rgb = np.asarray(ann["rgb"].get_data())[..., :3].astype(np.uint8).copy()
            d = np.asarray(ann["depth"].get_data(), dtype=np.float64).reshape(H, W).copy()
            img, ids = common.parse_instance_segmentation(ann["sem"].get_data())
            keep = [k for k, v in ids.items() if label in str(v).split(",")]
            return rgb, d, (np.isin(img, keep) if keep else np.zeros((H, W), bool))

        def joints22() -> Tuple[List[str], np.ndarray]:
            names, pts = common.extract_usd_skel_world_joints(stage, skelroot, skeleton)
            m = common.map_joints_to_smplx(names)
            idx = {n: i for i, n in enumerate(names)}
            if any(m[k] is None for k in common.SMPLX_BODY_JOINTS):
                raise RuntimeError(f"unmapped joints: {m}")
            return [m[k] for k in common.SMPLX_BODY_JOINTS], pts[[idx[m[k]] for k in common.SMPLX_BODY_JOINTS]]

        # --- Base-stance GT body measurements -----------------------------------------------------------------------
        verts0, _ = set_character_state(yaw0, {}, 0.0)
        app.update()
        meshes0 = e1.skinned_world_meshes(stage, skelroot)
        per_mesh = {
            k: {"vertices": int(len(p)), "z_min_m": float(p[:, 2].min()), "z_max_m": float(p[:, 2].max())}
            for k, (p, _) in meshes0.items()
        }
        bbc = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
        bbox = bbc.ComputeWorldBound(char_prim).ComputeAlignedRange()
        mesh_rng = [bbc.ComputeWorldBound(stage.GetPrimAtPath(k)).ComputeAlignedRange() for k in meshes0]
        mesh_z = [float(min(r.GetMin()[2] for r in mesh_rng)), float(max(r.GetMax()[2] for r in mesh_rng))]
        jn22, j0 = joints22()
        k22 = list(common.SMPLX_BODY_JOINTS)
        arm0 = p6._compute_arm_torso_angles_deg(*common.extract_usd_skel_world_joints(stage, skelroot, skeleton))
        gap_m, gap_info = _measure_inner_leg_gap_m(verts0, cxy, floor_z)
        body = {
            "usd_mesh_extent_z_m": mesh_z,
            "usd_mesh_extent_height_m": mesh_z[1] - mesh_z[0],
            "usd_skelroot_bound_z_m": [float(bbox.GetMin()[2]), float(bbox.GetMax()[2])],
            "skinned_mesh_z_m": [float(verts0[:, 2].min()), float(verts0[:, 2].max())],
            "skinned_mesh_height_m": float(verts0[:, 2].max() - verts0[:, 2].min()),
            "head_top_above_floor_m": float(verts0[:, 2].max() - floor_z),
            "head_joint_above_floor_m": float(j0[k22.index("head"), 2] - floor_z),
            "ankle_joints_above_floor_m": [float(j0[k22.index(k), 2] - floor_z) for k in ("left_ankle", "right_ankle")],
            "ankle_spacing_m": float(np.linalg.norm(j0[k22.index("left_ankle"), :2] - j0[k22.index("right_ankle"), :2])),
            "arm_to_torso_deg": {"left": float(arm0[0]), "right": float(arm0[1])},
            "inner_leg_gap_m": gap_info,
            "inner_leg_gap_median_m": gap_m,
            "materials": mat_info,
            "rig_calibration": calib,
            "meshes": per_mesh,
        }
        log(
            f"base stance: height={body['skinned_mesh_height_m']:.4f} m (usd extent {body['usd_mesh_extent_height_m']:.4f} m), "
            f"inner_leg_gap={gap_m*100:.1f} cm, ankle_spacing={body['ankle_spacing_m']*100:.1f} cm, "
            f"arms L={arm0[0]:.1f} R={arm0[1]:.1f} deg"
        )
        (gt / "body_gt.json").write_text(json.dumps(body, indent=1))
        faces0 = np.concatenate(
            [f + o for (_, f), o in zip(meshes0.values(), np.cumsum([0] + [len(p) for p, _ in meshes0.values()])[:-1])]
        ).astype(np.int32)
        np.savez_compressed(
            gt / "mesh_gt.npz",
            yaw_deg=yaw0,
            centre_xy=cxy,
            names=np.array(list(meshes0)),
            verts_world=verts0.astype(np.float32),
            faces=faces0,
            mesh_of_vertex=np.concatenate([np.full(len(p), i, np.int16) for i, (p, _) in enumerate(meshes0.values())]),
        )

        # --- Dry-check mode (30 frames: 15 A + 15 B) ----------------------------------------------------------------
        if args.dry_check:
            dry_rows = list(np.linspace(0, 599, 15, dtype=int)) + [600 + k * 4 for k in range(10)] + [730, 890, 1050, 1170, 1180]
            tiles = []
            bg_stats, whole_c = [], 0
            for idx_d, r_i in enumerate(dry_rows):
                seg, yaw, pdict, plat = compute_frame_motion(int(r_i), cfg)
                v_now, z_off = set_character_state(yaw, pdict, plat)
                for _ in range(4):
                    step()
                rgb, d, m = read()
                cv2.imwrite(str(seq / "rgb" / f"{idx_d:06d}.png"), rgb[..., ::-1])
                okb, bb = p6._whole_body_in_image(m, int(cc["border_margin_px"]))
                whole_c += int(okb)
                bg = rgb[~m]
                floor_roi = rgb[int(H * 0.72) :, :][~m[int(H * 0.72) :, :]]
                wall_roi = rgb[: int(H * 0.55), :][~m[: int(H * 0.55), :]]
                bg_stats.append({
                    "row": int(r_i), "seg": seg, "yaw": round(yaw, 1),
                    "bg_med": float(np.median(bg)), "bg_p5": float(np.percentile(bg, 5)), "bg_p95": float(np.percentile(bg, 95)),
                    "bg_clip_gt250": float((bg > 250).mean()),
                    "floor_std": float(floor_roi.std()) if len(floor_roi) else 0.0,
                    "wall_std": float(wall_roi.std()) if len(wall_roi) else 0.0,
                    "z_min_m": float(v_now[:, 2].min()), "whole_body": bool(okb),
                })
                if idx_d in (0, 3, 7, 11, 15, 17, 19, 21, 23, 25, 27, 29):
                    tile = rgb[..., ::-1].copy()
                    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(tile, cs, -1, (0, 255, 0), 1)
                    cv2.putText(tile, f"{seg} r{r_i} y{yaw:.0f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(tile, f"{seg} r{r_i} y{yaw:.0f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(tile)
            sheet = np.vstack([np.hstack(tiles[r * 4 : (r + 1) * 4]) for r in range(len(tiles) // 4)])
            cv2.imwrite(str(seq / "dry_check_sheet.png"), sheet)
            summary = {
                "dry_frames": len(dry_rows),
                "whole_body_fraction": whole_c / float(len(dry_rows)),
                "inner_leg_gap_cm": gap_m * 100.0,
                "arms_deg": {"left": float(arm0[0]), "right": float(arm0[1])},
                "bg_median_mean": float(np.mean([x["bg_med"] for x in bg_stats])),
                "bg_p5_min": float(np.min([x["bg_p5"] for x in bg_stats])),
                "bg_p95_max": float(np.max([x["bg_p95"] for x in bg_stats])),
                "bg_clip_gt250_max": float(np.max([x["bg_clip_gt250"] for x in bg_stats])),
                "floor_std_mean": float(np.mean([x["floor_std"] for x in bg_stats])),
                "wall_std_mean": float(np.mean([x["wall_std"] for x in bg_stats])),
                "sole_abs_z_max_mm": float(np.max([abs(x["z_min_m"] - floor_z) * 1000.0 for x in bg_stats])),
                "materials": mat_info,
                "rows": bg_stats,
            }
            (gt / "dry_check_report.json").write_text(json.dumps(summary, indent=2))
            log("DRY CHECK SUMMARY: " + json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
            return 0

        # --- Jump paircheck (large 40 deg yaw jumps before capture) -------------------------------------------------
        pc = cfg["paircheck"]
        n_pc, ddeg = int(pc["frames"]), float(pc["step_deg"])
        yaws_pc = [yaw0 + ddeg * k for k in range(n_pc)]
        set_character_state(yaws_pc[0] - ddeg, {}, 0.0)
        for _ in range(int(pc["settle_steps"])):
            step()
        single, jpc = [], []
        for y in yaws_pc:
            set_character_state(y, {}, 0.0)
            step()
            single.append(read())
            jpc.append(joints22()[1])
        settled: Dict[float, Any] = {}
        for y in sorted({round((y - yaw0) % 360.0, 6) for y in yaws_pc} | {round((yaws_pc[0] - ddeg - yaw0) % 360.0, 6)}):
            set_character_state(yaw0 + y, {}, 0.0)
            for _ in range(int(pc["settle_steps"])):
                step()
            settled[y] = read()
        rows_pc = []
        for k in range(1, n_pc):
            rgb, d, m = single[k]
            cur, prv = (settled[round((yaws_pc[k + o] - yaw0) % 360.0, 6)] for o in (0, -1))
            roi = m | cur[2] | prv[2]
            mad = lambda a, b: float(np.abs(a[roi].astype(np.float64) - b[roi].astype(np.float64)).mean())  # noqa: E731
            iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))  # noqa: E731
            dz = lambda b: float(np.abs(np.nan_to_num(d, posinf=0)[roi] - np.nan_to_num(b, posinf=0)[roi]).mean())  # noqa: E731
            rows_pc.append({
                "k": k,
                "joints_in_mask_current": e1.frac_in_mask(jpc[k], m, K, R, t),
                "joints_in_mask_previous": e1.frac_in_mask(jpc[k - 1], m, K, R, t),
                "mask_iou_settled_current": iou(m, cur[2]),
                "mask_iou_settled_previous": iou(m, prv[2]),
                "rgb_mad_settled_current": mad(rgb, cur[0]),
                "rgb_mad_settled_previous": mad(rgb, prv[0]),
                "depth_mad_m_settled_current": dz(cur[1]),
                "depth_mad_m_settled_previous": dz(prv[1]),
            })
        pair = {k: float(np.mean([r[k] for r in rows_pc])) for k in rows_pc[0] if k != "k"}
        pair["frames"] = len(rows_pc)
        pair["frames_joints_current_ge_previous"] = int(sum(r["joints_in_mask_current"] >= r["joints_in_mask_previous"] for r in rows_pc))
        log("paircheck (mean): " + json.dumps({k: round(v, 4) for k, v in pair.items()}))

        # --- Full 1,200-frame capture (Segment A 0..599 + Segment B 600..1199) --------------------------------------
        n_total = int(cc["seg_a_frames"]) + int(cc["seg_b_frames"])
        set_character_state(yaw0, {}, 0.0)
        for _ in range(int(pc["settle_steps"])):
            step()

        f_rgb = (seq / "rgb.txt").open("w")
        f_dep = (seq / "depth.txt").open("w")
        f_gt = (seq / "groundtruth.txt").open("w")
        f_fr = (seq / "frames.txt").open("w")
        src = f"isaac_sim {char_name} {Path(args.config).name}"
        f_rgb.write(f"# color images\n# file: '{src}'\n# timestamp filename\n")
        f_dep.write(f"# depth maps\n# file: '{src}'\n# timestamp filename\n")
        f_gt.write("# camera poses (static simulated camera, camera-to-world, OpenCV optical frame, floor z = 0)\n"
                   "# timestamp tx ty tz qx qy qz qw\n")
        f_pe = (gt / "persons_gt.csv").open("w")
        f_pe.write("row,t,id,x,y,z,yaw_deg,vx,vy,visible_px,facing_rel_cam_deg,segment\n")

        q = Gf.Matrix3d(*[float(v) for v in R.T.reshape(-1)]).ExtractRotation().GetQuat()
        qx, qy, qz = [float(v) for v in q.GetImaginary()]
        qw = float(q.GetReal())

        masks, yaws, jw_all, facing_all, t_all, seg_all = [], [], [], [], [], []
        depth_valid, depth_rng, whole, bboxes = [], [], 0, []
        bg_meds, bg_clips = [], []
        to_cam = math.atan2(-cxy[1], -cxy[0])

        # Dynamic skinned-mesh pairing check: store downsampled skinned vertices for every 6th frame (200 rows)
        chk_set = set(range(0, n_total, 6))
        chk_verts: Dict[int, np.ndarray] = {}
        eval30_set = set(_eval30_frame_set())
        eval30_verts: Dict[int, np.ndarray] = {}
        sub_stride = max(1, len(verts0) // 4000)

        t_start = time.perf_counter()
        for i in range(n_total):
            seg, yaw, pdict, plat = compute_frame_motion(i, cfg)
            v_now, z_off = set_character_state(yaw, pdict, plat)
            step()
            rgb, d, m = read()
            _, jw = joints22()
            ts = float(cc["t0_s"]) + i / float(fps)
            name = f"{i:06d}.png"
            cv2.imwrite(str(seq / "rgb" / name), rgb[..., ::-1])
            ok = np.isfinite(d) & (d > 0) & (d < 65.0)
            dmm = np.where(ok, np.round(np.where(ok, d, 0.0) * 1000.0), 0).astype(np.uint16)
            cv2.imwrite(str(seq / "depth" / name), dmm)
            cv2.imwrite(str(gt / "semantic_ids" / f"id{pid}" / name), m.astype(np.uint8) * 255)
            f_rgb.write(f"{ts:.6f} rgb/{name}\n")
            f_dep.write(f"{ts:.6f} depth/{name}\n")
            f_fr.write(f"{i:06d} rgb/{name}\n")
            f_gt.write(f"{ts:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

            lr = (
                jw[k22.index("left_shoulder")] - jw[k22.index("right_shoulder")]
                + jw[k22.index("left_hip")] - jw[k22.index("right_hip")]
            )
            fwd = np.cross(lr, np.array([0.0, 0.0, 1.0]))
            facing = math.degrees((math.atan2(fwd[1], fwd[0]) - to_cam + math.pi) % (2 * math.pi) - math.pi)
            jc = (jw - t) @ R
            (gt / "skeleton_gt" / f"{i:06d}.json").write_text(
                json.dumps({
                    "row": i, "t": ts, "segment": seg,
                    "persons": [{
                        "id": pid,
                        "root_xyz_m": [float(jw[0, 0]), float(jw[0, 1]), floor_z],
                        "root_yaw_deg": yaw,
                        "facing_rel_cam_deg": facing,
                        "joint_names": k22,
                        "joints_cam_m": np.round(jc, 6).tolist(),
                        "joints_world_m": np.round(jw, 6).tolist(),
                    }],
                })
            )
            f_pe.write(
                f"{i},{ts:.6f},{pid},{jw[0,0]:.4f},{jw[0,1]:.4f},{floor_z:.4f},{yaw:.4f},0,0,{int(m.sum())},{facing:.4f},{seg}\n"
            )
            okb, bb = p6._whole_body_in_image(m, int(cc["border_margin_px"]))
            whole += int(okb)
            bboxes.append(bb)
            masks.append(np.packbits(m))
            yaws.append(yaw)
            jw_all.append(jw)
            facing_all.append(facing)
            t_all.append(ts)
            seg_all.append(seg)
            depth_valid.append(float(ok.mean()))
            depth_rng.append([float(d[ok].min()), float(d[ok].max())] if ok.any() else [0.0, 0.0])

            if i in chk_set:
                chk_verts[i] = v_now[::sub_stride].astype(np.float32)
                bg = rgb[~m]
                bg_meds.append(float(np.median(bg)))
                bg_clips.append(float((bg > 250).mean()))
            if i in eval30_set:
                eval30_verts[i] = v_now.astype(np.float32)
            if i % 100 == 0 or i == 599 or i == 600:
                log(
                    f"row {i}/{n_total} ({seg}): yaw {yaw:.1f}, facing {facing:+.1f} deg, mask {int(m.sum())} px, "
                    f"bbox {bb}, depth valid {depth_valid[-1]*100:.2f} %, z_min={v_now[:,2].min():+.4f}"
                )
        cap_s = time.perf_counter() - t_start
        for f in (f_rgb, f_dep, f_gt, f_fr, f_pe):
            f.close()
        (seq / "skip_frames.txt").write_text("")
        (seq / "config.yaml").write_text(
            f"H: {H}\nW: {W}\nfx: {cam_cfg['fx']}\nfy: {cam_cfg['fy']}\ncx: {cam_cfg['cx']}\ncy: {cam_cfg['cy']}\n"
            f"crop_edge: 0\ndepth_scale: 1000.0\ncam_height_m: {cam_cfg['height_above_floor_m']}\nfloor_z_m: {floor_z}\n"
        )
        jw_all_np = np.stack(jw_all)
        np.savez_compressed(
            gt / "skeleton_gt.npz",
            joint_names=np.array(k22),
            usd_joint_paths=np.array(jn22),
            joints_world_m=jw_all_np,
            joints_cam_m=(jw_all_np - t) @ R,
            root_yaw_deg=np.array(yaws),
            facing_rel_cam_deg=np.array(facing_all),
            t=np.array(t_all),
            segment=np.array(seg_all),
        )
        np.savez_compressed(
            gt / "skinned_meshes_eval30.npz",
            frames=np.array(sorted(eval30_verts.keys()), dtype=np.int32),
            verts_world=np.stack([eval30_verts[k] for k in sorted(eval30_verts.keys())]),
            faces=faces0,
        )
        (gt / "owner.json").write_text(json.dumps({"target_id": pid, "character": char_name, "asset": char_url}, indent=1))
        (gt / "camera_gt.json").write_text(
            json.dumps({
                "K": K.tolist(), "width": W, "height": H, "R_world_from_cam_cv": R.tolist(),
                "t_world_m": t.tolist(), "pitch_up_deg": tilt[0], "roll_deg": tilt[1], "floor_z_m": floor_z,
            }, indent=1)
        )

        # --- Dynamic skinned-mesh pairing check & pelvis jump check -------------------------------------------------
        offs = list(range(-3, 4))
        vin = {o: [] for o in offs}
        for i in sorted(chk_verts.keys()):
            if i < 3 or i >= n_total - 3:
                continue
            v_i = chk_verts[i].astype(np.float64)
            for o in offs:
                m_o = np.unpackbits(masks[i + o])[: H * W].reshape(H, W).astype(bool)
                vin[o].append(e1.frac_in_mask(v_i, m_o, K, R, t))
        pelvis_steps = np.linalg.norm(np.diff(jw_all_np[:, 0, :], axis=0), axis=1)
        pelvis_jumps_gt10cm = int((pelvis_steps > 0.10).sum())
        capture_pair = {
            "rows_checked": len(vin[0]),
            "vertices_per_row": int(next(iter(chk_verts.values())).shape[0]),
            "mesh_vertices_in_mask_by_mask_offset": {str(o): float(np.mean(v)) for o, v in vin.items()},
            "best_offset_rows": int(max(offs, key=lambda o: np.mean(vin[o]))),
            "pelvis_step_max_cm": float(pelvis_steps.max() * 100.0),
            "pelvis_jumps_gt10cm": pelvis_jumps_gt10cm,
        }
        log("capture pairing: " + json.dumps(capture_pair))

        gap_ok = float(cc["min_inner_leg_gap_m"]) <= gap_m <= float(cc["max_inner_leg_gap_m"])
        a_ok = all(float(cc["apose_min_arm_deg"]) <= v <= float(cc["apose_max_arm_deg"]) for v in arm0)
        checks = {
            "frames": n_total,
            "whole_body_fraction": whole / float(n_total),
            "apose_held": bool(a_ok),
            "inner_leg_gap_m": gap_m,
            "inner_leg_gap_ok": bool(gap_ok),
            "depth_valid_fraction_min": float(np.min(depth_valid)),
            "depth_valid_fraction_mean": float(np.mean(depth_valid)),
            "depth_range_m": [float(np.min([r[0] for r in depth_rng])), float(np.max([r[1] for r in depth_rng]))],
            "mask_px_median": float(np.median([np.unpackbits(m).sum() for m in masks])),
            "bg_median_mean": float(np.mean(bg_meds)),
            "bg_clip_gt250_max": float(np.max(bg_clips)),
            "pelvis_jumps_gt10cm": pelvis_jumps_gt10cm,
            "paircheck_current_better": bool(
                pair["joints_in_mask_current"] > pair["joints_in_mask_previous"]
                and pair["mask_iou_settled_current"] > pair["mask_iou_settled_previous"]
                and pair["rgb_mad_settled_current"] < pair["rgb_mad_settled_previous"]
                and pair["depth_mad_m_settled_current"] < pair["depth_mad_m_settled_previous"]
            ),
            "capture_best_offset_is_current": capture_pair["best_offset_rows"] == 0,
        }
        log("checks: " + json.dumps(checks))
        overall_pass = bool(
            checks["whole_body_fraction"] == 1.0
            and checks["inner_leg_gap_ok"]
            and checks["paircheck_current_better"]
            and checks["capture_best_offset_is_current"]
            and checks["pelvis_jumps_gt10cm"] == 0
        )
        common.write_probe_json(
            gt / "e4_report.json",
            "E4",
            {
                "pass": overall_pass,
                "character": char_name,
                "isaac_version": isaac_version,
                "config": cfg,
                "render_settings": render_settings,
                "materials": mat_info,
                "checks": checks,
                "paircheck": {"mean": pair, "rows": rows_pc},
                "capture_pairing": capture_pair,
                "body": body,
                "capture_wall_s": cap_s,
            },
            log_tail=logs[-80:],
        )
        log(f"DONE {n_total} frames in {cap_s:.1f} s (pass={overall_pass}) -> {seq}")
    except Exception as exc:
        log(f"FATAL: {exc}\n{traceback.format_exc()}")
        (gt / "e4_error.txt").write_text("\n".join(logs))
        rc = 1
    finally:
        app.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
